import numpy as np
import pysindy as ps
from scipy.integrate import solve_ivp

# 1. Định nghĩa hệ chuẩn
def system(t, z):
    A, B, C, D = z
    dA = -0.5 * A + 0.1 * B * C
    dB = -0.2 * B + 0.5 * A - 0.1 * B * C
    dC = -0.1 * C + 0.3 * A * B
    dD = 0.4 * C - 0.2 * D
    return [dA, dB, dC, dD]

# 2. Tạo dữ liệu từ 3 kịch bản khác nhau (Multiple Trajectories)
t_eval = np.linspace(0, 20, 1000)
dt = t_eval[1] - t_eval[0]
seeds = [[2.0, 1.0, 0.5, 0.2], [1.0, 2.0, 0.1, 0.5], [0.5, 0.5, 2.0, 1.0]]
x_train_multi = []

for z0 in seeds:
    sol = solve_ivp(system, (0, 20), z0, t_eval=t_eval)
    x_train_multi.append(sol.y.T)

# 3. Cấu hình SINDy với STLSQ (đã sửa lỗi tham số)
# Dùng normalize_columns=True để các biến lệch nồng độ vẫn được tính công bằng
opt = ps.STLSQ(threshold=0.01, normalize_columns=False)

model = ps.SINDy(
    differentiation_method=ps.FiniteDifference(order=2),
    feature_library=ps.PolynomialLibrary(degree=2),
    optimizer=opt,
)

# Fit với nhiều quỹ đạo cùng lúc
model.fit(x_train_multi, t=dt, feature_names=["A", "B", "C", "D"])

print("\n--- Equations Found. ---")
model.print()