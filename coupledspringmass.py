import numpy as np
import pysindy as ps
from scipy.integrate import odeint
from bokeh.plotting import figure, curdoc
from bokeh.models import ColumnDataSource, Slider, Div
from bokeh.layouts import column, row

# 1. HÀM GIẢI PHƯƠNG TRÌNH VI PHÂN (Vật lý thực)
def coupled_spring_damping(z, t, k1, k2, c):
    x1, v1, x2, v2 = z
    # Phương trình vi phân: m=1
    dx1dt = v1
    dv1dt = -k1*x1 - k2*(x1 - x2) - c*v1  # Lực đàn hồi + Lực cản
    dx2dt = v2
    dv2dt = -k2*(x2 - x1) - c*v2
    return [dx1dt, dv1dt, dx2dt, dv2dt]

def generate_data(k1, k2, c, noise):
    t = np.linspace(0, 20, 1000)
    z0 = [1.0, 0.0, -1.0, 0.0] # Vị trí ban đầu
    z = odeint(coupled_spring_damping, z0, t, args=(k1, k2, c))
    # Thêm nhiễu
    z_noisy = z + np.random.normal(0, noise, z.shape)
    return t, z_noisy

# 2. KHỞI TẠO BOKEH
t, z = generate_data(2.0, 1.0, 0.2, 0.02)
source = ColumnDataSource(data={'t': t, 'x1': z[:, 0], 'x2': z[:, 2]})

# WIDGETS
k1_s = Slider(start=0.5, end=5.0, value=2.0, step=0.5, title="Spring k1")
c_s = Slider(start=0.0, end=1.0, value=0.5,step=0.1, title="Friction (c)")
noise_s = Slider(start=0, end=0.1, value=0.05,step=0.01, title="Noise")

p = figure(title="Spring with friction", width=600, height=350)
p.line('t', 'x1', source=source, color="blue", legend_label="Vật 1")
p.line('t', 'x2', source=source, color="red", legend_label="Vật 2")

res_div = Div(text="", width=800)

def update(attr, old, new):
    t, z = generate_data(k1_s.value, 1.0, c_s.value, noise_s.value)
    source.data = {'t': t, 'x1': z[:, 0], 'x2': z[:, 2]}
    
    # SINDY DISCOVERY
    # Ta dùng PolynomialLibrary bậc 1 vì đây là hệ tuyến tính
    lib = ps.PolynomialLibrary(degree=1)
    # Dùng bộ tính đạo hàm có lọc nhiễu (Smoothed Finite Difference)
    diff = ps.SmoothedFiniteDifference()
    
    model = ps.SINDy(feature_library=lib, differentiation_method=diff, 
                     optimizer=ps.STLSQ(threshold=0.05))
    model.fit(z, t=t[1]-t[0])
    
    # Trích xuất hệ số ma sát tìm được từ cột vận tốc (v1 - cột index 1)
    coeffs = model.coefficients()
    c_found = -coeffs[1, 2] # Hệ số của v1 trong phương trình dv1/dt
    
    res_div.text = f"""
    <div style="padding:15px; background:#f9f9f9; border:2px solid #333; border-radius:10px;">
        <h3>Equation Discovery</h3>
        <p>True friction(c): <b>{c_s.value:.2f}</b></p>
        <p>pySINDy found friction: <b style="color:red;">{c_found:.3f}</b></p>
    </div>
    """

for s in [k1_s, c_s, noise_s]:
    s.on_change('value_throttled', update)

update(None, None, None)
curdoc().add_root(column(row(column(k1_s, c_s, noise_s), p), res_div))