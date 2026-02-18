import numpy as np
import pysindy as ps
from scipy.integrate import solve_ivp
from bokeh.plotting import figure, curdoc
from bokeh.models import ColumnDataSource, Slider, Div
from bokeh.layouts import column, row

# 1. HÀM MÔ PHỎNG VẬT LÝ (GROUND TRUTH)
def simulate_system(m1, m2, k1, k2, k3):
    def deriv(t, z):
        x1, v1, x2, v2 = z
        # Phương trình Newton: F = ma
        dv1 = (-k1 * x1 + k2 * (x2 - x1)) / m1
        dv2 = (-k2 * (x2 - x1) - k3 * x2) / m2
        return [v1, dv1, v2, dv2]
    
    t_eval = np.linspace(0, 20, 500) 
    # Điều kiện ban đầu: Vật 1 lệch 1m, Vật 2 đứng yên
    sol = solve_ivp(deriv, (0, 20), [1.0, 0.0, 0.0, 0.0], t_eval=t_eval)
    return t_eval, sol.y

# 2. KHỞI TẠO DỮ LIỆU BAN ĐẦU
t_init, y_init = simulate_system(1.0, 1.0, 1.0, 1.0, 1.0)
source = ColumnDataSource(data={'t': t_init, 'x1': y_init[0], 'x2': y_init[2]})

# 3. HỆ THỐNG ĐIỀU KHIỂN (WIDGETS)
m1_s = Slider(start=0.5, end=5.0, value=1.0, step=0.1, title="Mass m1")
m2_s = Slider(start=0.5, end=5.0, value=1.0, step=0.1, title="Mass m2")
k1_s = Slider(start=0.5, end=5.0, value=1.0, step=0.1, title="Spring k1 (Left)")
k2_s = Slider(start=0.0, end=5.0, value=1.0, step=0.1, title="Spring k2 (Middle)")
k3_s = Slider(start=0.5, end=5.0, value=1.0, step=0.1, title="Spring k3 (Right)")

# Widgets bổ sung cho tính năng Noise và Threshold
noise_s = Slider(start=0, end=0.1, value=0.02, step=0.005, title="Noise Level (σ)")
thresh_s = Slider(start=0.01, end=0.5, value=0.05, step=0.01, title="SINDy Threshold")

# 4. ĐỒ THỊ
p = figure(title="SINDy Discovery: Clean vs Noisy Data Analysis", 
           width=800, height=350, y_range=[-1.5, 1.5])
p.line('t', 'x1', source=source, color="red", line_width=2, legend_label="m1 Position")
p.line('t', 'x2', source=source, color="blue", line_width=2, legend_label="m2 Position")

# 5. KHU VỰC HIỂN THỊ BẢNG SO SÁNH (VARIATION)
result_div = Div(text="", styles={
    'background': '#ffffff', 
    'padding': '15px', 
    'border': '2px solid #333',
    'border-radius': '8px',
    'font-family': 'monospace'
}, width=850)

# 6. HÀM CẬP NHẬT REAL-TIME
def update(attr, old, new):
    # Lấy thông số hiện tại
    m1, m2 = m1_s.value, m2_s.value
    k1, k2, k3 = k1_s.value, k2_s.value, k3_s.value
    
    # Bước a: Tạo dữ liệu sạch
    t_new, y_clean = simulate_system(m1, m2, k1, k2, k3)
    
    # Bước b: Tạo dữ liệu nhiễu (Gaussian Noise)
    noise = np.random.normal(0, noise_s.value, y_clean.shape)
    y_noisy = y_clean + noise
    
    # Cập nhật đồ thị hiển thị dữ liệu có nhiễu
    source.data = {'t': t_new, 'x1': y_noisy[0], 'x2': y_noisy[2]}
    
    # Bước c: Chạy SINDy cho dữ liệu SẠCH (đối chứng)
    model_c = ps.SINDy(optimizer=ps.STLSQ(threshold=0.01))
    model_c.fit(y_clean.T, t=t_new[1]-t_new[0], feature_names=["x1", "v1", "x2", "v2"])
    eq_c = model_c.equations()
    
    # Bước d: Chạy SINDy cho dữ liệu NHIỄU
    model_n = ps.SINDy(optimizer=ps.STLSQ(threshold=thresh_s.value))
    model_n.fit(y_noisy.T, t=t_new[1]-t_new[0], feature_names=["x1", "v1", "x2", "v2"])
    eq_n = model_n.equations()
    
    # Bước e: Tính toán Lý thuyết (Theoretical Ground Truth)
    th_v1_x1 = (-k1 - k2) / m1
    th_v1_x2 = k2 / m1
    th_v2_x1 = k2 / m2
    th_v2_x2 = (-k2 - k3) / m2
    
    # Bước f: Render bảng so sánh Variation
    html = f"""
    <h3 style="margin-top:0; color: #2c3e50;">SINDy Robustness Benchmark</h3>
    <table style="width:100%; border-collapse: collapse; text-align: left;">
        <tr style="background-color: #f2f2f2;">
            <th style="border: 1px solid #999; padding: 8px;">Source</th>
            <th style="border: 1px solid #999; padding: 8px;">Acceleration Equation (v1')</th>
            <th style="border: 1px solid #999; padding: 8px;">Acceleration Equation (v2')</th>
        </tr>
        <tr>
            <td style="border: 1px solid #999; padding: 8px;"><b>Theory</b></td>
            <td style="border: 1px solid #999; padding: 8px;">{th_v1_x1:.3f}x1 + {th_v1_x2:.3f}x2</td>
            <td style="border: 1px solid #999; padding: 8px;">{th_v2_x1:.3f}x1 + {th_v2_x2:.3f}x2</td>
        </tr>
        <tr style="color: #1d3557;">
            <td style="border: 1px solid #999; padding: 8px;"><b>Clean Data</b></td>
            <td style="border: 1px solid #999; padding: 8px;">{eq_c[1]}</td>
            <td style="border: 1px solid #999; padding: 8px;">{eq_c[3]}</td>
        </tr>
        <tr style="color: #e63946; background-color: #fff5f5;">
            <td style="border: 1px solid #999; padding: 8px;"><b>Noisy Data (σ={noise_s.value})</b></td>
            <td style="border: 1px solid #999; padding: 8px;">{eq_n[1]}</td>
            <td style="border: 1px solid #999; padding: 8px;">{eq_n[3]}</td>
        </tr>
    </table>
    """
    result_div.text = html

# Gắn sự kiện lắng nghe cho TẤT CẢ Sliders
all_sliders = [m1_s, m2_s, k1_s, k2_s, k3_s, noise_s, thresh_s]
for s in all_sliders:
    s.on_change('value_throttled', update)

# Chạy cập nhật lần đầu tiên
update(None, None, None)

# 7. LAYOUT
inputs = column(*all_sliders, width=250)
layout = column(row(inputs, p), result_div)

curdoc().add_root(layout)