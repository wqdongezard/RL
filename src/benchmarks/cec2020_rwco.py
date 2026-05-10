from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np

from src.core.problem import ConstrainedProblem

# Selected from MTO-Platform-1.9:
# MTO/Problems/Single-task/CEC20-RWCO.
#
# 筛选原则：
# - 单目标约束优化
# - 不依赖外部数据文件
# - 当前实现保持连续变量语义
# - 暂不混入显式取整的混合整数题
#
# The MTO MATLAB implementation returns already-clipped constraint violations.
# This module exposes raw constraints instead, matching ConstrainedProblem:
# inequality c(x) <= 0 and equality h(x) = 0.


@dataclass
class RWCOSpec:
    name: str
    source_id: int
    title: str
    dim: int
    lower: np.ndarray
    upper: np.ndarray
    objective: Callable[[np.ndarray], float]
    ineq: Callable[[np.ndarray], np.ndarray]
    eq: Callable[[np.ndarray], np.ndarray]
    eq_tolerance: float = 1e-4


class CEC2020RWCOProblem(ConstrainedProblem):
    """CEC2020 real-world constrained optimization problem wrapper."""

    def __init__(self, spec: RWCOSpec) -> None:
        self.spec = spec
        super().__init__(
            name=spec.name,
            dim=spec.dim,
            lower_bounds=spec.lower,
            upper_bounds=spec.upper,
            eq_tolerance=spec.eq_tolerance,
        )

    def objective(self, x: np.ndarray) -> float:
        return float(self.spec.objective(np.asarray(x, dtype=float)))

    def inequality_constraints(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.spec.ineq(np.asarray(x, dtype=float)), dtype=float)

    def equality_constraints(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(self.spec.eq(np.asarray(x, dtype=float)), dtype=float)

    def task_metadata(self) -> dict:
        metadata = super().task_metadata()
        metadata.update(
            {
                "benchmark": "CEC2020_RWCO",
                "source_id": int(self.spec.source_id),
                "title": self.spec.title,
            }
        )
        return metadata


def _empty(_: np.ndarray) -> np.ndarray:
    return np.zeros(0, dtype=float)


def _safe_den(value: float, eps: float = 1e-12) -> float:
    if abs(value) <= eps:
        return eps if value >= 0.0 else -eps
    return float(value)


def _safe_acos(value: float, tol: float = 1e-9) -> float:
    if not np.isfinite(value) or value < -1.0 - tol or value > 1.0 + tol:
        return float("nan")
    return float(np.arccos(np.clip(value, -1.0, 1.0)))


def _safe_asin(value: float, tol: float = 1e-9) -> float:
    if not np.isfinite(value) or value < -1.0 - tol or value > 1.0 + tol:
        return float("nan")
    return float(np.arcsin(np.clip(value, -1.0, 1.0)))


def _golden_section_minimum(
    func: Callable[[float], float],
    left: float,
    right: float,
    iterations: int = 48,
) -> float:
    invphi = (np.sqrt(5.0) - 1.0) / 2.0
    c = right - invphi * (right - left)
    d = left + invphi * (right - left)
    fc = func(c)
    fd = func(d)
    penalty = 1e12

    if not np.isfinite(fc):
        fc = penalty
    if not np.isfinite(fd):
        fd = penalty

    for _ in range(iterations):
        if fc <= fd:
            right = d
            d = c
            fd = fc
            c = right - invphi * (right - left)
            fc = func(c)
            if not np.isfinite(fc):
                fc = penalty
        else:
            left = c
            c = d
            fc = fd
            d = left + invphi * (right - left)
            fd = func(d)
            if not np.isfinite(fd):
                fd = penalty

    return float(min(fc, fd))


def _robot_gripper_force(x: np.ndarray, z: float) -> float:
    a, b, c, e, _, length, _ = x
    radial = np.sqrt((length - z) ** 2 + e**2)
    if radial <= 1e-12 or a <= 1e-12 or b <= 1e-12 or c <= 1e-12:
        return float("nan")

    alpha = _safe_acos((a**2 + (length - z) ** 2 + e**2 - b**2) / (2.0 * a * radial))
    beta = _safe_acos((b**2 + (length - z) ** 2 + e**2 - a**2) / (2.0 * b * radial))
    if not np.isfinite(alpha) or not np.isfinite(beta):
        return float("nan")

    den = 2.0 * c * np.cos(alpha + np.arctan2(e, length - z))
    if abs(den) <= 1e-12:
        return float("nan")
    return float(100.0 * b * np.sin(alpha + beta) / den)


def _robot_gripper_obj11(x: np.ndarray, mode: int) -> float:
    def _target(z: float) -> float:
        force = _robot_gripper_force(x, z)
        if not np.isfinite(force):
            return float("nan")
        return force if mode == 1 else -force

    return _golden_section_minimum(_target, 0.0, 99.9999)


def _rwco01_obj(x: np.ndarray) -> float:
    return float(35.0 * x[0] ** 0.6 + 35.0 * x[1] ** 0.6)


def _rwco01_eq(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            200.0 * x[0] * x[3] - x[2],
            200.0 * x[1] * x[5] - x[4],
            x[2] - 10000.0 * (x[6] - 100.0),
            x[4] - 10000.0 * (300.0 - x[6]),
            x[2] - 10000.0 * (600.0 - x[7]),
            x[4] - 10000.0 * (900.0 - x[8]),
            x[3] * np.log(abs(x[7] - 100.0) + 1e-8)
            - x[3] * np.log(600.0 - x[6] + 1e-8)
            - x[7]
            + x[6]
            + 500.0,
            x[5] * np.log(abs(x[8] - x[6]) + 1e-8)
            - x[5] * np.log(600.0)
            - x[8]
            + x[6]
            + 600.0,
        ],
        dtype=float,
    )


def _rwco02_obj(x: np.ndarray) -> float:
    return float((x[0] / (120.0 * x[3])) ** 0.6 + (x[1] / (80.0 * x[4])) ** 0.6 + (x[2] / (40.0 * x[5])) ** 0.6)


def _rwco02_eq(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            x[0] - 10000.0 * (x[6] - 100.0),
            x[1] - 10000.0 * (x[7] - x[6]),
            x[2] - 10000.0 * (500.0 - x[7]),
            x[0] - 10000.0 * (300.0 - x[8]),
            x[1] - 10000.0 * (400.0 - x[9]),
            x[2] - 10000.0 * (600.0 - x[10]),
            x[3] * np.log(abs(x[8] - 100.0) + 1e-8)
            - x[3] * np.log(300.0 - x[6] + 1e-8)
            - x[8]
            - x[6]
            + 400.0,
            x[4] * np.log(abs(x[9] - x[6]) + 1e-8)
            - x[4] * np.log(abs(400.0 - x[7]) + 1e-8)
            - x[9]
            + x[6]
            - x[7]
            + 400.0,
            x[5] * np.log(abs(x[10] - x[7]) + 1e-8) - x[5] * np.log(100.0) - x[10] + x[7] + 100.0,
        ],
        dtype=float,
    )


def _rwco03_obj(x: np.ndarray) -> float:
    return float(
        -1.715 * x[0]
        - 0.035 * x[0] * x[5]
        - 4.0565 * x[2]
        - 10.0 * x[1]
        + 0.063 * x[2] * x[4]
    )


def _rwco03_ineq(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            0.0059553571 * x[5] ** 2 * x[0] + 0.88392857 * x[2] - 0.1175625 * x[5] * x[0] - x[0],
            1.1088 * x[0] + 0.1303533 * x[0] * x[5] - 0.0066033 * x[0] * x[5] ** 2 - x[2],
            6.66173269 * x[5] ** 2 + 172.39878 * x[4] - 56.596669 * x[3] - 191.20592 * x[5] - 10000.0,
            1.08702 * x[5] + 0.32175 * x[3] - 0.03762 * x[5] ** 2 - x[4] + 56.85075,
            0.006198 * x[6] * x[3] * x[2] + 2462.3121 * x[1] - 25.125634 * x[1] * x[3] - x[2] * x[3],
            161.18996 * x[2] * x[3] + 5000.0 * x[1] * x[3] - 489510.0 * x[1] - x[2] * x[3] * x[6],
            0.33 * x[6] - x[4] + 44.333333,
            0.022556 * x[4] - 0.007595 * x[6] - 1.0,
            0.00061 * x[2] - 0.0005 * x[0] - 1.0,
            0.819672 * x[0] - x[2] + 0.819672,
            24500.0 * x[1] - 250.0 * x[1] * x[3] - x[2] * x[3],
            1020.4082 * x[3] * x[1] + 1.2244898 * x[2] * x[3] - 100000.0 * x[1],
            6.25 * x[0] * x[5] + 6.25 * x[0] - 7.625 * x[2] - 100000.0,
            1.22 * x[2] - x[5] * x[0] - x[0] + 1.0,
        ],
        dtype=float,
    )


def _rwco04_obj(x: np.ndarray) -> float:
    return float(-x[3])


def _rwco04_ineq(x: np.ndarray) -> np.ndarray:
    return np.array([np.sqrt(x[4]) + np.sqrt(x[5]) - 4.0], dtype=float)


def _rwco04_eq(x: np.ndarray) -> np.ndarray:
    k1 = 0.09755988
    k2 = 0.99 * k1
    k3 = 0.0391908
    k4 = 0.9 * k3
    return np.array(
        [
            x[0] + k1 * x[1] * x[4] - 1.0,
            x[1] - x[0] + k2 * x[1] * x[5],
            x[2] + x[0] + k3 * x[2] * x[4] - 1.0,
            x[3] - x[2] + x[1] - x[0] + k4 * x[3] * x[5],
        ],
        dtype=float,
    )


def _rwco05_obj(x: np.ndarray) -> float:
    return float(-(9.0 * x[0] + 15.0 * x[1] - 6.0 * x[2] - 16.0 * x[3] - 10.0 * (x[4] + x[5])))


def _rwco05_ineq(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            x[8] * x[6] + 2.0 * x[4] - 2.5 * x[0],
            x[8] * x[7] + 2.0 * x[5] - 1.5 * x[1],
        ],
        dtype=float,
    )


def _rwco05_eq(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            x[6] + x[7] - x[2] - x[3],
            x[0] - x[6] - x[4],
            x[1] - x[7] - x[5],
            x[8] * x[6] + x[8] * x[7] - 3.0 * x[2] - x[3],
        ],
        dtype=float,
    )


def _rwco06_obj(x: np.ndarray) -> float:
    return float(0.9979 + 0.00432 * x[4] + 0.01517 * x[12])


def _rwco06_eq(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            x[0] + x[1] + x[2] + x[3] - 300.0,
            x[5] - x[6] - x[7],
            x[8] - x[9] - x[10] - x[11],
            x[13] - x[14] - x[15] - x[16],
            x[17] - x[18] - x[19],
            x[4] * x[20] - x[5] * x[21] - x[8] * x[22],
            x[4] * x[23] - x[5] * x[24] - x[8] * x[25],
            x[4] * x[26] - x[5] * x[27] - x[8] * x[28],
            x[12] * x[29] - x[13] * x[30] - x[17] * x[31],
            x[12] * x[32] - x[13] * x[33] - x[17] * x[34],
            x[12] * x[35] - x[13] * x[36] - x[17] * x[37],
            (x[0] / 3.0) + x[14] * x[30] - x[4] * x[20],
            (x[0] / 3.0) + x[14] * x[33] - x[4] * x[23],
            (x[0] / 3.0) + x[14] * x[36] - x[4] * x[26],
            (x[1] / 3.0) + x[9] * x[22] - x[12] * x[29],
            (x[1] / 3.0) + x[9] * x[25] - x[12] * x[32],
            (x[1] / 3.0) + x[9] * x[28] - x[12] * x[35],
            (x[2] / 3.0) + x[6] * x[21] + x[10] * x[22] + x[15] * x[30] + x[18] * x[31] - 30.0,
            (x[2] / 3.0) + x[6] * x[24] + x[10] * x[25] + x[15] * x[33] + x[18] * x[34] - 50.0,
            (x[2] / 3.0) + x[6] * x[27] + x[10] * x[28] + x[15] * x[36] + x[18] * x[37] - 30.0,
            x[20] + x[23] + x[26] - 1.0,
            x[21] + x[24] + x[27] - 1.0,
            x[22] + x[25] + x[28] - 1.0,
            x[29] + x[32] + x[35] - 1.0,
            x[30] + x[33] + x[36] - 1.0,
            x[31] + x[34] + x[37] - 1.0,
            x[24],
            x[27],
            x[22],
            x[36],
            x[31],
            x[34],
        ],
        dtype=float,
    )


def _rwco07_obj(x: np.ndarray) -> float:
    coeff = np.array(
        [
            [0.23947, 0.75835],
            [-0.0139904, -0.0661588],
            [0.0093514, 0.0338147],
            [0.0077308, 0.0373349],
            [-0.0005719, 0.0016371],
            [0.0042656, 0.0288996],
        ],
        dtype=float,
    )
    first = coeff[0, 0] + (
        coeff[1, 0] + coeff[2, 0] * x[23] + coeff[3, 0] * x[27] + coeff[4, 0] * x[32] + coeff[5, 0] * x[33]
    ) * x[4]
    second = coeff[0, 1] + (
        coeff[1, 1] + coeff[2, 1] * x[25] + coeff[3, 1] * x[30] + coeff[4, 1] * x[37] + coeff[5, 1] * x[38]
    ) * x[12]
    return float(first + second)


def _rwco07_eq(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            x[0] + x[1] + x[2] + x[3] - 300.0,
            x[5] - x[6] - x[7],
            x[8] - x[9] - x[10] - x[11],
            x[13] - x[14] - x[15] - x[16],
            x[17] - x[18] - x[19],
            x[5] * x[20] - x[23] * x[24],
            x[13] * x[21] - x[25] * x[26],
            x[8] * x[22] - x[27] * x[28],
            x[17] * x[29] - x[30] * x[31],
            x[24] - x[4] * x[32],
            x[28] - x[4] * x[33],
            x[34] - x[4] * x[35],
            x[36] - x[12] * x[37],
            x[26] - x[12] * x[38],
            x[31] - x[12] * x[39],
            x[24] - x[5] * x[20] - x[8] * x[40],
            x[28] - x[5] * x[41] - x[8] * x[22],
            x[34] - x[5] * x[42] - x[8] * x[43],
            x[36] - x[13] * x[44] - x[17] * x[45],
            x[26] - x[13] * x[21] - x[17] * x[46],
            x[31] - x[13] * x[47] - x[17] * x[29],
            (x[0] / 3.0) + x[14] * x[44] - x[24],
            (x[0] / 3.0) + x[14] * x[21] - x[28],
            (x[0] / 3.0) + x[14] * x[47] - x[34],
            (x[1] / 3.0) + x[9] * x[40] - x[36],
            (x[1] / 3.0) + x[9] * x[22] - x[26],
            (x[1] / 3.0) + x[9] * x[43] - x[31],
            x[32] + x[33] + x[35] - 1.0,
            x[20] + x[41] + x[42] - 1.0,
            x[40] + x[22] + x[43] - 1.0,
            x[37] + x[38] + x[39] - 1.0,
            x[44] + x[21] + x[47] - 1.0,
            x[45] + x[46] + x[29] - 1.0,
            x[42],
            x[45],
            (x[2] / 3.0) + x[6] * x[20] + x[10] * x[40] + x[15] * x[44] + x[18] * x[45] - 30.0,
            (x[2] / 3.0) + x[6] * x[41] + x[10] * x[22] + x[15] * x[21] + x[18] * x[46] - 50.0,
            (x[2] / 3.0) + x[6] * x[42] + x[10] * x[43] + x[15] * x[47] + x[18] * x[29] - 30.0,
        ],
        dtype=float,
    )


def _rwco15_obj(x: np.ndarray) -> float:
    return float(
        0.7854 * x[0] * x[1] ** 2 * (3.3333 * x[2] ** 2 + 14.9334 * x[2] - 43.0934)
        - 1.508 * x[0] * (x[5] ** 2 + x[6] ** 2)
        + 7.477 * (x[5] ** 3 + x[6] ** 3)
        + 0.7854 * (x[3] * x[5] ** 2 + x[4] * x[6] ** 2)
    )


def _rwco15_ineq(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            -x[0] * x[1] ** 2 * x[2] + 27.0,
            -x[0] * x[1] ** 2 * x[2] ** 2 + 397.5,
            -x[1] * x[5] ** 4 * x[2] * x[3] ** (-3.0) + 1.93,
            -x[1] * x[6] ** 4 * x[2] / x[4] ** 3 + 1.93,
            10.0 * x[5] ** (-3.0) * np.sqrt(16.91e6 + (745.0 * x[3] / (x[1] * x[2])) ** 2) - 1100.0,
            10.0 * x[6] ** (-3.0) * np.sqrt(157.5e6 + (745.0 * x[4] / (x[1] * x[2])) ** 2) - 850.0,
            x[1] * x[2] - 40.0,
            -x[0] / x[1] + 5.0,
            x[0] / x[1] - 12.0,
            1.5 * x[5] - x[3] + 1.9,
            1.1 * x[6] - x[4] + 1.9,
        ],
        dtype=float,
    )


def _rwco16_obj(x: np.ndarray) -> float:
    return float(
        63098.88 * x[1] * x[3] * x[11]
        + 5441.5 * x[1] ** 2 * x[11]
        + 115055.5 * x[1] ** 1.664 * x[5]
        + 6172.27 * x[1] ** 2 * x[5]
        + 63098.88 * x[0] * x[2] * x[10]
        + 5441.5 * x[0] ** 2 * x[10]
        + 115055.5 * x[0] ** 1.664 * x[4]
        + 6172.27 * x[0] ** 2 * x[4]
        + 140.53 * x[0] * x[10]
        + 281.29 * x[2] * x[10]
        + 70.26 * x[0] ** 2
        + 281.29 * x[0] * x[2]
        + 281.29 * x[2] ** 2
        + 14437.0
        * x[7] ** 1.8812
        * x[11] ** 0.3424
        * x[9]
        * x[13] ** (-1.0)
        * x[0] ** 2
        * x[6]
        * x[8] ** (-1.0)
        + 20470.2 * x[6] ** 2.893 * x[10] ** 0.316 * x[0] ** 2
    )


def _rwco16_ineq(x: np.ndarray) -> np.ndarray:
    return np.array(
        [
            1.524 / x[6] - 1.0,
            1.524 / x[7] - 1.0,
            0.07789 * x[0] - 2.0 * x[8] / x[6] - 1.0,
            7.05305 * x[0] ** 2 * x[9] / (x[8] * x[7] * x[1] * x[13]) - 1.0,
            0.0833 * x[13] / x[12] - 1.0,
            0.04771 * x[9] * x[7] ** 1.8812 * x[11] ** 0.3424 - 1.0,
            0.0488 * x[8] * x[6] ** 1.893 * x[10] ** 0.316 - 1.0,
            0.0099 * x[0] / x[2] - 1.0,
            0.0193 * x[1] / x[3] - 1.0,
            0.0298 * x[0] / x[4] - 1.0,
            47.136 * x[1] ** 0.333 / x[9] * x[11]
            - 1.333 * x[7] * x[12] ** 2.1195
            + 62.08 * x[12] ** 2.1195 * x[7] ** 0.2 / (x[11] * x[9])
            - 1.0,
            0.056 * x[1] / x[5] - 1.0,
            2.0 / x[8] - 1.0,
            2.0 / x[9] - 1.0,
            x[11] / x[10] - 1.0,
        ],
        dtype=float,
    )


def _rwco17_obj(x: np.ndarray) -> float:
    return float(x[0] ** 2 * x[1] * (x[2] + 2.0))


def _rwco17_ineq(x: np.ndarray) -> np.ndarray:
    den = 12566.0 * (x[1] * x[0] ** 3 - x[0] ** 4)
    return np.array(
        [
            1.0 - (x[1] ** 3 * x[2]) / (71785.0 * x[0] ** 4),
            (4.0 * x[1] ** 2 - x[0] * x[1]) / _safe_den(float(den)) + 1.0 / (5108.0 * x[0] ** 2) - 1.0,
            1.0 - 140.45 * x[0] / (x[1] ** 2 * x[2]),
            (x[0] + x[1]) / 1.5 - 1.0,
        ],
        dtype=float,
    )


def _rwco19_obj(x: np.ndarray) -> float:
    return float(1.10471 * x[0] ** 2 * x[1] + 0.04811 * x[2] * x[3] * (14.0 + x[1]))


def _rwco19_ineq(x: np.ndarray) -> np.ndarray:
    p = 6000.0
    length = 14.0
    delta_max = 0.25
    elastic_modulus = 30.0e6
    shear_modulus = 12.0e6
    tau_max = 13600.0
    sigma_max = 30000.0

    pc = (
        4.013
        * elastic_modulus
        * np.sqrt(x[2] ** 2 * x[3] ** 6 / 30.0)
        / length**2
        * (1.0 - x[2] / (2.0 * length) * np.sqrt(elastic_modulus / (4.0 * shear_modulus)))
    )
    sigma = 6.0 * p * length / (x[3] * x[2] ** 2)
    delta = 6.0 * p * length**3 / (elastic_modulus * x[2] ** 2 * x[3])
    j = 2.0 * (np.sqrt(2.0) * x[0] * x[1] * (x[1] ** 2 / 4.0 + (x[0] + x[2]) ** 2 / 4.0))
    r = np.sqrt(x[1] ** 2 / 4.0 + (x[0] + x[2]) ** 2 / 4.0)
    moment = p * (length + x[1] / 2.0)
    tau_prime_prime = moment * r / j
    tau_prime = p / (np.sqrt(2.0) * x[0] * x[1])
    tau = np.sqrt(tau_prime**2 + 2.0 * tau_prime * tau_prime_prime * x[1] / (2.0 * r) + tau_prime_prime**2)

    return np.array(
        [
            tau - tau_max,
            sigma - sigma_max,
            x[0] - x[3],
            delta - delta_max,
            p - pc,
        ],
        dtype=float,
    )


def _rwco20_obj(x: np.ndarray) -> float:
    return float((2.0 * np.sqrt(2.0) * x[0] + x[1]) * 100.0)


def _rwco20_ineq(x: np.ndarray) -> np.ndarray:
    den = _safe_den(float(np.sqrt(2.0) * x[0] ** 2 + 2.0 * x[0] * x[1]))
    den_3 = _safe_den(float(np.sqrt(2.0) * x[1] + x[0]))
    return np.array(
        [
            2.0 * (np.sqrt(2.0) * x[0] + x[1]) / den - 2.0,
            2.0 * x[1] / den - 2.0,
            2.0 / den_3 - 2.0,
        ],
        dtype=float,
    )


def _rwco21_obj(x: np.ndarray) -> float:
    rho = 0.0000078
    return float(np.pi * (x[1] ** 2 - x[0] ** 2) * x[2] * (x[4] + 1.0) * rho)


def _rwco21_ineq(x: np.ndarray) -> np.ndarray:
    mf = 3.0
    ms = 40.0
    iz = 55.0
    speed = 250.0
    t_max = 15.0
    safety = 1.5
    delta = 0.5
    vsr_max = 10.0
    p_max = 1.0
    mu = 0.6
    l_max = 30.0
    delta_r = 20.0

    rsr = (2.0 / 3.0) * (x[1] ** 3 - x[0] ** 3) / _safe_den(float(x[1] ** 2 * x[0] ** 2))
    vsr = np.pi * rsr * speed / 30.0
    area = np.pi * (x[1] ** 2 - x[0] ** 2)
    prz = x[3] / _safe_den(float(area))
    angular_speed = np.pi * speed / 30.0
    mh = (
        (2.0 / 3.0)
        * mu
        * x[3]
        * x[4]
        * (x[1] ** 3 - x[0] ** 3)
        / _safe_den(float(x[1] ** 2 - x[0] ** 2))
    )
    braking_time = iz * angular_speed / _safe_den(float(mh + mf))

    return np.array(
        [
            -x[1] + x[0] + delta_r,
            (x[4] + 1.0) * (x[2] + delta) - l_max,
            prz - p_max,
            prz * vsr - p_max * vsr_max,
            vsr - vsr_max,
            braking_time - t_max,
            safety * ms - mh,
            -braking_time,
        ],
        dtype=float,
    )


def _rwco23_obj(x: np.ndarray) -> float:
    d1 = x[0] * 1e-3
    d2 = x[1] * 1e-3
    d3 = x[2] * 1e-3
    d4 = x[3] * 1e-3
    width = x[4] * 1e-3
    speed = 350.0
    n1 = 750.0
    n2 = 450.0
    n3 = 250.0
    n4 = 150.0
    rho = 7200.0
    return float(
        rho
        * width
        * np.pi
        / 4.0
        * (
            d1**2 * (1.0 + (n1 / speed) ** 2)
            + d2**2 * (1.0 + (n2 / speed) ** 2)
            + d3**2 * (1.0 + (n3 / speed) ** 2)
            + d4**2 * (1.0 + (n4 / speed) ** 2)
        )
    )


def _rwco23_ineq(x: np.ndarray) -> np.ndarray:
    d1 = x[0] * 1e-3
    d2 = x[1] * 1e-3
    d3 = x[2] * 1e-3
    d4 = x[3] * 1e-3
    width = x[4] * 1e-3
    speed = 350.0
    n1 = 750.0
    n2 = 450.0
    n3 = 250.0
    n4 = 150.0
    center = 3.0
    mu = 0.35
    stress = 1.75e6
    thickness = 8e-3

    r1 = np.exp(mu * (np.pi - 2.0 * _safe_asin((n1 / speed - 1.0) * d1 / (2.0 * center))))
    r2 = np.exp(mu * (np.pi - 2.0 * _safe_asin((n2 / speed - 1.0) * d2 / (2.0 * center))))
    r3 = np.exp(mu * (np.pi - 2.0 * _safe_asin((n3 / speed - 1.0) * d3 / (2.0 * center))))
    r4 = np.exp(mu * (np.pi - 2.0 * _safe_asin((n4 / speed - 1.0) * d4 / (2.0 * center))))

    p1 = (
        stress
        * thickness
        * width
        * (1.0 - np.exp(-mu * (np.pi - 2.0 * _safe_asin((n1 / speed - 1.0) * d1 / (2.0 * center)))))
        * np.pi
        * d1
        * n1
        / 60.0
    )
    p2 = (
        stress
        * thickness
        * width
        * (1.0 - np.exp(-mu * (np.pi - 2.0 * _safe_asin((n2 / speed - 1.0) * d2 / (2.0 * center)))))
        * np.pi
        * d2
        * n2
        / 60.0
    )
    p3 = (
        stress
        * thickness
        * width
        * (1.0 - np.exp(-mu * (np.pi - 2.0 * _safe_asin((n3 / speed - 1.0) * d3 / (2.0 * center)))))
        * np.pi
        * d3
        * n3
        / 60.0
    )
    p4 = (
        stress
        * thickness
        * width
        * (1.0 - np.exp(-mu * (np.pi - 2.0 * _safe_asin((n4 / speed - 1.0) * d4 / (2.0 * center)))))
        * np.pi
        * d4
        * n4
        / 60.0
    )

    return np.array(
        [
            -r1 + 2.0,
            -r2 + 2.0,
            -r3 + 2.0,
            -r4 + 2.0,
            -p1 + (0.75 * 745.6998),
            -p2 + (0.75 * 745.6998),
            -p3 + (0.75 * 745.6998),
            -p4 + (0.75 * 745.6998),
        ],
        dtype=float,
    )


def _rwco23_eq(x: np.ndarray) -> np.ndarray:
    d1 = x[0] * 1e-3
    d2 = x[1] * 1e-3
    d3 = x[2] * 1e-3
    d4 = x[3] * 1e-3
    speed = 350.0
    n1 = 750.0
    n2 = 450.0
    n3 = 250.0
    n4 = 150.0
    center = 3.0

    c1 = np.pi * d1 / 2.0 * (1.0 + n1 / speed) + (n1 / speed - 1.0) ** 2 * d1**2 / (4.0 * center) + 2.0 * center
    c2 = np.pi * d2 / 2.0 * (1.0 + n2 / speed) + (n2 / speed - 1.0) ** 2 * d2**2 / (4.0 * center) + 2.0 * center
    c3 = np.pi * d3 / 2.0 * (1.0 + n3 / speed) + (n3 / speed - 1.0) ** 2 * d3**2 / (4.0 * center) + 2.0 * center
    c4 = np.pi * d4 / 2.0 * (1.0 + n4 / speed) + (n4 / speed - 1.0) ** 2 * d4**2 / (4.0 * center) + 2.0 * center
    return np.array([c1 - c2, c1 - c3, c1 - c4], dtype=float)


def _rwco24_obj(x: np.ndarray) -> float:
    value = -_robot_gripper_obj11(x, 2) - _robot_gripper_obj11(x, 1)
    if not np.isfinite(value):
        return 1e4
    return float(value)


def _rwco24_ineq(x: np.ndarray) -> np.ndarray:
    a, b, c, e, finger, length, delta = x
    y_min = 50.0
    y_max = 100.0
    y_goal = 150.0
    z_max = 99.9999

    radial_0 = np.sqrt(length**2 + e**2)
    radial_m = np.sqrt((length - z_max) ** 2 + e**2)
    if radial_0 <= 1e-12 or radial_m <= 1e-12:
        return np.full(7, 1e4, dtype=float)

    alpha_0 = _safe_acos((a**2 + length**2 + e**2 - b**2) / (2.0 * a * radial_0))
    beta_0 = _safe_acos((b**2 + length**2 + e**2 - a**2) / (2.0 * b * radial_0))
    alpha_m = _safe_acos((a**2 + (length - z_max) ** 2 + e**2 - b**2) / (2.0 * a * radial_m))
    beta_m = _safe_acos((b**2 + (length - z_max) ** 2 + e**2 - a**2) / (2.0 * b * radial_m))
    if not np.all(np.isfinite([alpha_0, beta_0, alpha_m, beta_m])):
        return np.full(7, 1e4, dtype=float)

    alpha_0 = alpha_0 + np.arctan2(e, length)
    beta_0 = beta_0 - np.arctan2(e, length)
    alpha_m = alpha_m + np.arctan2(e, length - z_max)
    beta_m = beta_m - np.arctan2(e, length - z_max)

    y_xmin = 2.0 * (e + finger + c * np.sin(beta_m + delta))
    y_xmax = 2.0 * (e + finger + c * np.sin(beta_0 + delta))

    values = np.array(
        [
            y_xmin - y_min,
            -y_xmin,
            y_max - y_xmax,
            y_xmax - y_goal,
            length**2 + e**2 - (a + b) ** 2,
            b**2 - (a - e) ** 2 - (length - z_max) ** 2,
            z_max - length,
        ],
        dtype=float,
    )
    values[~np.isfinite(values)] = 1e4
    return values


def _rwco25_obj(x: np.ndarray) -> float:
    r, ro, mu, flow = x
    gamma = 0.0307
    coeff = 0.5
    exponent = -3.55
    c1 = 10.04
    speed = 750.0

    p_value = (np.log10(np.log10(8.122e6 * mu + 0.8)) - c1) / exponent
    delta_t = 2.0 * (10.0**p_value - 560.0)
    ef = 9336.0 * flow * gamma * coeff * delta_t
    film = (2.0 * np.pi * speed / 60.0) ** 2 * 2.0 * np.pi * mu / _safe_den(float(ef)) * (r**4 / 4.0 - ro**4 / 4.0) - 1e-5
    po = (6.0 * mu * flow / (np.pi * _safe_den(float(film)) ** 3)) * np.log(r / ro)
    return float((flow * po / 0.7 + ef) / 12.0)


def _rwco25_ineq(x: np.ndarray) -> np.ndarray:
    r, ro, mu, flow = x
    gamma = 0.0307
    coeff = 0.5
    exponent = -3.55
    c1 = 10.04
    ws = 101000.0
    p_max = 1000.0
    delta_t_max = 50.0
    h_min = 0.001
    gravity = 386.4
    speed = 750.0

    p_value = (np.log10(np.log10(8.122e6 * mu + 0.8)) - c1) / exponent
    delta_t = 2.0 * (10.0**p_value - 560.0)
    ef = 9336.0 * flow * gamma * coeff * delta_t
    film = (2.0 * np.pi * speed / 60.0) ** 2 * 2.0 * np.pi * mu / _safe_den(float(ef)) * (r**4 / 4.0 - ro**4 / 4.0) - 1e-5
    po = (6.0 * mu * flow / (np.pi * _safe_den(float(film)) ** 3)) * np.log(r / ro)
    load = np.pi * po / 2.0 * (r**2 - ro**2) / _safe_den(float(np.log(r / ro) - 1e-5))

    return np.array(
        [
            ws - load,
            po - p_max,
            delta_t - delta_t_max,
            h_min - film,
            ro - r,
            gamma / _safe_den(float(gravity * po)) * (flow / _safe_den(float(2.0 * np.pi * r * film))) - 0.001,
            load / (np.pi * (r**2 - ro**2) + 1e-5) - 5000.0,
        ],
        dtype=float,
    )


def _rwco29_obj(x: np.ndarray) -> float:
    return float(
        8.61e5 * x[0] ** 0.5 * x[1] * x[2] ** (-2.0 / 3.0) * x[3] ** (-0.5)
        + 3.69e4 * x[2]
        + 7.72e8 * x[0] ** (-1.0) * x[1] ** 0.219
        - 765.43e6 * x[0] ** (-1.0)
    )


def _rwco29_ineq(x: np.ndarray) -> np.ndarray:
    return np.array([x[3] * x[1] ** (-2.0) + x[1] ** (-2.0) - 1.0], dtype=float)


def _rwco31_obj(x: np.ndarray) -> float:
    return float((1.0 / 6.931 - (x[0] * x[1]) / (x[2] * x[3])) ** 2)


def _rwco32_obj(x: np.ndarray) -> float:
    return float(5.3578547 * x[2] ** 2 + 0.8356891 * x[0] * x[4] + 37.293239 * x[0] - 40792.141)


def _rwco32_ineq(x: np.ndarray) -> np.ndarray:
    g1 = 85.334407 + 0.0056858 * x[1] * x[4] + 0.0006262 * x[0] * x[3] - 0.0022053 * x[2] * x[4]
    g2 = 80.51249 + 0.0071317 * x[1] * x[4] + 0.0029955 * x[0] * x[1] + 0.0021813 * x[2] ** 2
    g3 = 9.300961 + 0.0047026 * x[2] * x[4] + 0.0012547 * x[0] * x[2] + 0.0019085 * x[2] * x[3]
    return np.array(
        [
            g1 - 92.0,
            -g1,
            g2 - 110.0,
            -g2 + 90.0,
            g3 - 25.0,
            -g3 + 20.0,
        ],
        dtype=float,
    )


PROBLEM_SPECS: Dict[str, RWCOSpec] = {
    "rwco01": RWCOSpec(
        "rwco01",
        1,
        "Heat exchanger network design case 1",
        9,
        np.array([0.0, 0.0, 0.0, 0.0, 1000.0, 0.0, 100.0, 100.0, 100.0], dtype=float),
        np.array([10.0, 200.0, 100.0, 200.0, 2_000_000.0, 600.0, 600.0, 600.0, 900.0], dtype=float),
        _rwco01_obj,
        _empty,
        _rwco01_eq,
    ),
    "rwco02": RWCOSpec(
        "rwco02",
        2,
        "Heat exchanger network design case 2",
        11,
        np.array([1.0e4, 1.0e4, 1.0e4, 0.0, 0.0, 0.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=float),
        np.array(
            [0.819e6, 1.131e6, 2.05e6, 0.05074, 0.05074, 0.05074, 200.0, 300.0, 300.0, 300.0, 400.0],
            dtype=float,
        ),
        _rwco02_obj,
        _empty,
        _rwco02_eq,
    ),
    "rwco03": RWCOSpec(
        "rwco03",
        3,
        "Optimal operation of alkylation unit",
        7,
        np.array([1000.0, 0.0, 2000.0, 0.0, 0.0, 0.0, 0.0], dtype=float),
        np.array([2000.0, 100.0, 4000.0, 100.0, 100.0, 20.0, 200.0], dtype=float),
        _rwco03_obj,
        _rwco03_ineq,
        _empty,
    ),
    "rwco04": RWCOSpec(
        "rwco04",
        4,
        "Reactor network design",
        6,
        np.array([0.0, 0.0, 0.0, 0.0, 1e-5, 1e-5], dtype=float),
        np.array([1.0, 1.0, 1.0, 1.0, 16.0, 16.0], dtype=float),
        _rwco04_obj,
        _rwco04_ineq,
        _rwco04_eq,
    ),
    "rwco05": RWCOSpec(
        "rwco05",
        5,
        "Haverly pooling problem",
        9,
        np.zeros(9, dtype=float),
        np.array([100.0, 200.0, 100.0, 100.0, 100.0, 100.0, 200.0, 100.0, 200.0], dtype=float),
        _rwco05_obj,
        _rwco05_ineq,
        _rwco05_eq,
    ),
    "rwco06": RWCOSpec(
        "rwco06",
        6,
        "Blending-pooling-separation problem",
        38,
        np.zeros(38, dtype=float),
        np.array(
            [
                90.0,
                150.0,
                90.0,
                150.0,
                90.0,
                90.0,
                150.0,
                90.0,
                90.0,
                90.0,
                150.0,
                150.0,
                90.0,
                90.0,
                150.0,
                90.0,
                150.0,
                90.0,
                150.0,
                90.0,
                1.0,
                1.2,
                1.0,
                1.0,
                1.0,
                0.5,
                1.0,
                1.0,
                0.5,
                0.5,
                0.5,
                1.2,
                0.5,
                1.2,
                1.2,
                0.5,
                1.2,
                1.2,
            ],
            dtype=float,
        ),
        _rwco06_obj,
        _empty,
        _rwco06_eq,
    ),
    "rwco07": RWCOSpec(
        "rwco07",
        7,
        "Propane, isobutane, n-butane nonsharp separation",
        48,
        np.array(
            [
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.849999,
                0.0,
                0.849999,
                0.0,
                0.849999,
                0.0,
                0.0,
                0.849999,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ],
            dtype=float,
        ),
        np.array(
            [
                35.0,
                90.0,
                90.0,
                140.0,
                90.0,
                35.0,
                35.0,
                35.0,
                35.0,
                35.0,
                35.0,
                35.0,
                90.0,
                90.0,
                90.0,
                35.0,
                35.0,
                35.0,
                35.0,
                35.0,
                1.0,
                1.0,
                1.0,
                1.0,
                30.0,
                1.0,
                30.0,
                1.0,
                30.0,
                1.0,
                1.0,
                30.0,
                1.0,
                1.0,
                30.0,
                1.0,
                30.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
                1.0,
            ],
            dtype=float,
        ),
        _rwco07_obj,
        _empty,
        _rwco07_eq,
    ),
    "rwco15": RWCOSpec(
        "rwco15",
        15,
        "Speed reducer design",
        7,
        np.array([2.6, 0.7, 17.0, 7.3, 7.3, 2.9, 5.0], dtype=float),
        np.array([3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5], dtype=float),
        _rwco15_obj,
        _rwco15_ineq,
        _empty,
    ),
    "rwco16": RWCOSpec(
        "rwco16",
        16,
        "Industrial refrigeration system design",
        14,
        np.full(14, 0.001, dtype=float),
        np.full(14, 5.0, dtype=float),
        _rwco16_obj,
        _rwco16_ineq,
        _empty,
    ),
    "rwco17": RWCOSpec(
        "rwco17",
        17,
        "Tension/compression spring design",
        3,
        np.array([0.05, 0.25, 2.0], dtype=float),
        np.array([2.0, 1.3, 15.0], dtype=float),
        _rwco17_obj,
        _rwco17_ineq,
        _empty,
    ),
    "rwco19": RWCOSpec(
        "rwco19",
        19,
        "Welded beam design",
        4,
        np.array([0.125, 0.1, 0.1, 0.1], dtype=float),
        np.array([2.0, 10.0, 10.0, 2.0], dtype=float),
        _rwco19_obj,
        _rwco19_ineq,
        _empty,
    ),
    "rwco20": RWCOSpec(
        "rwco20",
        20,
        "Three-bar truss design",
        2,
        np.zeros(2, dtype=float),
        np.ones(2, dtype=float),
        _rwco20_obj,
        _rwco20_ineq,
        _empty,
    ),
    "rwco21": RWCOSpec(
        "rwco21",
        21,
        "Multiple disk clutch brake design",
        5,
        np.array([60.0, 90.0, 1.0, 0.0, 2.0], dtype=float),
        np.array([80.0, 110.0, 3.0, 1000.0, 9.0], dtype=float),
        _rwco21_obj,
        _rwco21_ineq,
        _empty,
    ),
    "rwco23": RWCOSpec(
        "rwco23",
        23,
        "Step-cone pulley problem",
        5,
        np.zeros(5, dtype=float),
        np.array([60.0, 60.0, 90.0, 90.0, 90.0], dtype=float),
        _rwco23_obj,
        _rwco23_ineq,
        _rwco23_eq,
    ),
    "rwco24": RWCOSpec(
        "rwco24",
        24,
        "Robot gripper problem",
        7,
        np.array([10.0, 10.0, 100.0, 0.0, 10.0, 100.0, 1.0], dtype=float),
        np.array([150.0, 150.0, 200.0, 50.0, 150.0, 300.0, 3.14], dtype=float),
        _rwco24_obj,
        _rwco24_ineq,
        _empty,
    ),
    "rwco25": RWCOSpec(
        "rwco25",
        25,
        "Hydro-static thrust bearing design",
        4,
        np.array([1.0, 1.0, 1e-6, 1.0], dtype=float),
        np.array([16.0, 16.0, 16e-6, 16.0], dtype=float),
        _rwco25_obj,
        _rwco25_ineq,
        _empty,
    ),
    "rwco29": RWCOSpec(
        "rwco29",
        29,
        "Gas transmission compressor design",
        4,
        np.array([20.0, 1.0, 20.0, 0.1], dtype=float),
        np.array([50.0, 10.0, 50.0, 60.0], dtype=float),
        _rwco29_obj,
        _rwco29_ineq,
        _empty,
    ),
    "rwco31": RWCOSpec(
        "rwco31",
        31,
        "Gear train design problem",
        4,
        np.full(4, 12.0, dtype=float),
        np.full(4, 60.0, dtype=float),
        _rwco31_obj,
        _empty,
        _empty,
    ),
    "rwco32": RWCOSpec(
        "rwco32",
        32,
        "Himmelblau nonlinear optimization problem",
        5,
        np.array([78.0, 33.0, 27.0, 27.0, 27.0], dtype=float),
        np.array([102.0, 45.0, 45.0, 45.0, 45.0], dtype=float),
        _rwco32_obj,
        _rwco32_ineq,
        _empty,
    ),
}


def _normalize_name(name: str) -> str:
    key = name.lower().strip().replace("-", "_")
    for prefix in ("cec2020_rwco", "cec20_rwco", "rwco"):
        if key.startswith(prefix):
            raw_id = key[len(prefix) :].strip("_")
            if raw_id.isdigit():
                candidate = f"rwco{int(raw_id):02d}"
                if candidate in PROBLEM_SPECS:
                    return candidate
    return key


PROBLEM_REGISTRY: Dict[str, Callable[[], ConstrainedProblem]] = {
    key: (lambda k=key: CEC2020RWCOProblem(PROBLEM_SPECS[k])) for key in PROBLEM_SPECS
}


def build_cec2020_rwco_problem(name: str) -> ConstrainedProblem:
    key = _normalize_name(name)
    if key not in PROBLEM_REGISTRY:
        available = ", ".join(sorted(PROBLEM_REGISTRY.keys()))
        raise KeyError(f"Unknown CEC2020 RWCO task '{name}'. Available: {available}")
    return PROBLEM_REGISTRY[key]()


def list_cec2020_rwco_problems() -> list[str]:
    return sorted(PROBLEM_REGISTRY.keys())
