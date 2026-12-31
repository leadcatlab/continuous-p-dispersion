"""
The comparison at equal time (paper/BASELINE_PROTOCOL.md), one trial per call:

    python -m tsgo.experiments.baselines SOLVER CONTAINER METRIC P SEED BUDGET

SOLVER is tsgo, ipopt, slsqp or gurobi. The other solvers are given the problem as a constrained program,

    maximize D subject to d(c_i, c_j) >= 2D for i < j, and s(c_i) >= D for all i,

and IPOPT and SLSQP restart from random configurations until the budget ends. Every radius is scored by D(X), the
routine that certifies our own results. It writes a JSON file with the trace [(seconds, best D(X) so far)].

Ported from tsgo.experiments.cop_baselines and budget_trial of version 1, with the same formulation and settings.
"""

import json
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import minimize

from tsgo.boundary import signed_distance
from tsgo.container import Container
from tsgo.driver import global_search
from tsgo.energy import largest_radius
from tsgo.experiments.cells import (
    CONVEX,
    Run,
    load_container,
    make_norm,
    trial_file,
    write_atomically,
)
from tsgo.norms import Euclidean, Norm, SupNorm, Taxicab
from tsgo.polish import polish

SMOOTHING = 1e-6  # of |t| and max under l1 and l-inf, relative to the container's size


def vertices(container: Container) -> np.ndarray:
    return np.concatenate([face.edges[0] for face in container.faces])


def half_spaces(container: Container) -> tuple[np.ndarray, np.ndarray]:
    """
    For a convex container, unit normals N pointing into it and a point P on each face: inside is N . (x - P) >= 0.
    """
    center = vertices(container).mean(axis=0)
    normals = np.array([face.normal for face in container.faces], dtype=float)
    points = np.array([face.vertices[0] for face in container.faces], dtype=float)
    normals[((center - points) * normals).sum(axis=1) < 0] *= -1
    return normals, points


def certified(points: np.ndarray, container: Container, norm: Norm) -> float:
    return max(0.0, largest_radius(points, container, norm))


class Program:
    """
    The constrained program for one container, p and norm, with its derivatives. The variables are the 3p coordinates
    and D.
    """

    def __init__(self, container: Container, name: str, p: int, norm: Norm) -> None:
        self.container, self.p, self.norm = container, p, norm
        corners = vertices(container)
        self.low, self.high = corners.min(axis=0), corners.max(axis=0)
        self.size = float((self.high - self.low).max())
        self.delta = SMOOTHING * self.size
        self.first, self.second = np.triu_indices(p, 1)
        self.convex = name in CONVEX
        if self.convex:
            self.normals, self.on_faces = half_spaces(container)
            self.duals = norm.dual(self.normals)
        self.n = 3 * p + 1
        self.m = len(self.first) + p * (len(container.faces) if self.convex else 1)
        self._seen, self._clearances = None, None

    def pairs(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        # The distance of every pair, smoothed under l1 and l-inf, its derivative, and the power of 2D to compare with.
        gaps = points[self.first] - points[self.second]
        if isinstance(self.norm, Euclidean):
            return (gaps**2).sum(axis=1), 2 * gaps, 2
        if isinstance(self.norm, Taxicab):
            sizes = np.sqrt(gaps**2 + self.delta**2)
            return sizes.sum(axis=1), gaps / sizes, 1
        assert isinstance(self.norm, SupNorm)
        z = np.concatenate([gaps, -gaps], axis=1) / self.delta
        largest = z.max(axis=1, keepdims=True)
        weights = np.exp(z - largest)
        values = self.delta * (np.log(weights.sum(axis=1)) + largest[:, 0])
        weights /= weights.sum(axis=1, keepdims=True)
        return values, weights[:, :3] - weights[:, 3:], 1

    def clearances(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # s and its gradient, kept for the last X: solvers ask for the constraints and then their derivatives there.
        seen = points.tobytes()
        if seen != self._seen:
            distances, _, gradients = signed_distance(points, self.container, self.norm)
            self._seen, self._clearances = seen, (distances, gradients)
        return self._clearances

    def constraints(self, z: np.ndarray) -> np.ndarray:
        points, radius = z[:-1].reshape(self.p, 3), float(z[-1])
        values, _, power = self.pairs(points)
        between = values - (2 * radius) ** power
        if self.convex:
            heights = ((points[:, None] - self.on_faces) * self.normals).sum(axis=-1)
            inside = (heights - radius * self.duals).ravel()
        else:
            inside = self.clearances(points)[0] - radius
        return np.concatenate([between, inside])

    def jacobian(self, z: np.ndarray) -> np.ndarray:
        points, radius = z[:-1].reshape(self.p, 3), float(z[-1])
        jacobian = np.zeros((self.m, self.n))
        _, gradients, power = self.pairs(points)
        rows = np.arange(len(self.first))
        for k in range(3):
            jacobian[rows, 3 * self.first + k] = gradients[:, k]
            jacobian[rows, 3 * self.second + k] = -gradients[:, k]
        jacobian[rows, -1] = -8 * radius if power == 2 else -2.0
        row = len(rows)
        inward = None if self.convex else self.clearances(points)[1]
        for i in range(self.p):
            block = self.normals if self.convex else inward[i : i + 1]
            jacobian[row : row + len(block), 3 * i : 3 * i + 3] = block
            jacobian[row : row + len(block), -1] = -self.duals if self.convex else -1.0
            row += len(block)
        return jacobian

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        low = np.append(np.tile(self.low, self.p), 0.0)
        high = np.append(np.tile(self.high, self.p), self.size)
        return low, high

    def start(self, rng: np.random.Generator) -> np.ndarray:
        points = self.container.sample(self.p, rng)
        return np.append(points.ravel(), max(certified(points, self.container, self.norm), 1e-9))


def ipopt_solve(program: Program, z0: np.ndarray, seconds: float) -> tuple[np.ndarray, bool, int]:
    import cyipopt

    deadline = perf_counter() + seconds

    class Problem:
        def intermediate(self, *args) -> bool:
            return perf_counter() < deadline

        def objective(self, z: np.ndarray) -> float:
            return -float(z[-1])

        def gradient(self, z: np.ndarray) -> np.ndarray:
            gradient = np.zeros_like(z)
            gradient[-1] = -1.0
            return gradient

        def constraints(self, z: np.ndarray) -> np.ndarray:
            return program.constraints(z)

        def jacobian(self, z: np.ndarray) -> np.ndarray:
            return program.jacobian(z).ravel()

    low, high = program.bounds()
    problem = cyipopt.Problem(
        n=program.n,
        m=program.m,
        problem_obj=Problem(),
        lb=low,
        ub=high,
        cl=np.zeros(program.m),
        cu=np.full(program.m, 2e19),
    )
    options = {
        'print_level': 0,
        'sb': 'yes',
        'hessian_approximation': 'limited-memory',
        'tol': 1e-8,
        'constr_viol_tol': 1e-8,
        'max_iter': 3000,
        'max_wall_time': max(10 * seconds, 1e-3),
    }
    for key, value in options.items():
        problem.add_option(key, value)
    z, info = problem.solve(z0)
    return z, info['status'] in (0, 1), int(info['status'])


def slsqp_solve(program: Program, z0: np.ndarray, seconds: float) -> tuple[np.ndarray, bool, int]:
    low, high = program.bounds()
    downhill = -np.eye(program.n)[-1]
    result = minimize(
        lambda z: -z[-1],
        z0,
        jac=lambda z: downhill,
        method='SLSQP',
        bounds=list(zip(low, high, strict=True)),
        constraints=[{'type': 'ineq', 'fun': program.constraints, 'jac': program.jacobian}],
        options={'maxiter': 500, 'ftol': 1e-12},
    )
    return result.x, bool(result.success), int(result.status)


def multi_start(solver: str, run: Run, budget: float) -> dict:
    """
    Solve from random starts until the budget ends. A solve under way then is finished; the trace has its time.
    """
    container, norm = load_container(run.container), make_norm(run.metric)
    program = Program(container, run.container, run.p, norm)
    solve = {'ipopt': ipopt_solve, 'slsqp': slsqp_solve}[solver]
    rng = np.random.default_rng(run.seed)
    start = perf_counter()
    best, trace, solves = 0.0, [], []
    while perf_counter() - start < budget:
        z, converged, status = solve(program, program.start(rng), budget - (perf_counter() - start))
        radius = certified(z[:-1].reshape(run.p, 3), container, norm)
        best = max(best, radius)
        elapsed = perf_counter() - start
        trace.append((elapsed, best))
        solves.append(
            {
                't': elapsed,
                'reported_D': float(z[-1]),
                'certified_D': radius,
                'converged': converged,
                'status': status,
            }
        )
    return {'trace': trace, 'solves': solves, 'best': best, 'starts': len(solves)}


def tsgo_trial(run: Run, budget: float) -> dict:
    """
    Our algorithm, iterating until the budget ends. The trace has the polished radius of the best configuration so far,
    which is what a run stopped there would return.
    """
    container, norm = load_container(run.container), make_norm(run.metric)
    start = perf_counter()
    trace: list[tuple[float, float]] = []
    last = [-np.inf, 0.0]  # D* and the polished radius there

    def record(points: np.ndarray, radius: float) -> None:
        if radius > last[0]:
            last[:] = radius, polish(points, container, norm)[1]
        trace.append((perf_counter() - start, max(last[1], trace[-1][1] if trace else 0.0)))

    result = global_search(
        container,
        run.p,
        norm,
        run.seed,
        time_limit=budget,
        until_time_limit=True,
        on_iteration=record,
    )
    best = max([result.radius if result else 0.0, *(radius for _, radius in trace)])
    return {'trace': trace, 'best': best, 'starts': len(trace), 'feasible': result is not None}


def gurobi_model(container: Container, p: int):
    """
    The l2 program in a convex container for Gurobi's spatial branch-and-bound: the model, the centers c[i, k] and D.
    The centers are ordered by their first coordinate, which removes the p! relabelings.
    """
    import gurobipy as gp

    normals, points = half_spaces(container)
    corners = vertices(container)
    low, high = corners.min(axis=0), corners.max(axis=0)
    offsets = -(normals * points).sum(axis=1)

    model = gp.Model('cpdp')
    model.Params.OutputFlag = 0
    model.Params.NonConvex = 2
    centers = model.addVars(
        p,
        3,
        lb=[low[k] for _ in range(p) for k in range(3)],
        ub=[high[k] for _ in range(p) for k in range(3)],
    )
    radius = model.addVar(lb=0.0, ub=float((high - low).max()) / 2)
    model.setObjective(radius, gp.GRB.MAXIMIZE)
    for i in range(p):
        for normal, offset in zip(normals, offsets, strict=True):
            model.addConstr(
                gp.quicksum(normal[k] * centers[i, k] for k in range(3)) + offset >= radius
            )
    for i in range(p):
        for j in range(i + 1, p):
            squares = gp.quicksum(
                (centers[i, k] - centers[j, k]) * (centers[i, k] - centers[j, k]) for k in range(3)
            )
            model.addConstr(squares >= 4 * radius * radius)
    for i in range(p - 1):
        model.addConstr(centers[i, 0] <= centers[i + 1, 0])
    return model, centers, radius


def gurobi_trial(run: Run, budget: float) -> dict:
    """
    Gurobi from a cold start on one thread. Every incumbent is scored by D(X), because Gurobi accepts violations within
    its tolerance. Its proven upper bound is traced too.
    """
    from gurobipy import GRB

    container, norm = load_container(run.container), make_norm(run.metric)
    model, centers, radius = gurobi_model(container, run.p)
    model.Params.TimeLimit = 10 * budget  # a backstop; the callback stops on perf_counter
    model.Params.Threads = 1
    model.Params.Seed = run.seed
    model.Params.MIPGap = 1e-6
    start = perf_counter()
    best, trace, bounds, solves = [0.0], [], [], []
    variables = [centers[i, k] for i in range(run.p) for k in range(3)]

    def callback(found, where) -> None:
        elapsed = perf_counter() - start
        if elapsed >= budget:
            found.terminate()
        elif where == GRB.Callback.MIPSOL:
            points = np.asarray(found.cbGetSolution(variables)).reshape(run.p, 3)
            score = certified(points, container, norm)
            best[0] = max(best[0], score)
            trace.append((elapsed, best[0]))
            solves.append(
                {
                    't': elapsed,
                    'reported_D': float(found.cbGetSolution(radius)),
                    'certified_D': score,
                }
            )
        elif where == GRB.Callback.MIP:
            bound = float(found.cbGet(GRB.Callback.MIP_OBJBND))
            if not bounds or (bound < bounds[-1][1] - 1e-12 and elapsed - bounds[-1][0] >= 1):
                bounds.append((elapsed, bound))

    model.optimize(callback)
    if model.SolCount:
        bounds.append((perf_counter() - start, float(model.ObjBound)))
    return {
        'trace': trace,
        'bound_trace': bounds,
        'solves': solves,
        'best': best[0],
        'starts': len(solves),
        'status': int(model.Status),
    }


def trial(solver: str, run: Run, budget: float) -> None:
    path = trial_file(solver, run)
    if path.exists():
        print(f'{solver} {run} already done', flush=True)
        return
    start = perf_counter()
    if solver == 'tsgo':
        found = tsgo_trial(run, budget)
    elif solver == 'gurobi':
        found = gurobi_trial(run, budget)
    else:
        found = multi_start(solver, run, budget)
    found.update(run._asdict(), solver=solver, budget=budget, wall=perf_counter() - start)
    write_atomically(path, lambda file: file.write(json.dumps(found).encode()))
    print(f'{solver} {run} best={found["best"]:.8f} starts={found["starts"]}', flush=True)


if __name__ == '__main__':
    solver, container, metric, p, seed, budget = sys.argv[1:7]
    trial(solver, Run(container, metric, int(p), int(seed)), float(budget))
