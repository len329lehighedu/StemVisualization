import numpy as np
from bokeh.plotting import figure, show
from bokeh.models import ColumnDataSource, Slider, CustomJS
from bokeh.layouts import column, row

# 1. Tạo dữ liệu ban đầu
t = np.linspace(0, 20, 500)
x1 = np.cos(t) # Giả lập đơn giản để làm mẫu tương tác
x2 = 0.5 * np.cos(1.5 * t)

source = ColumnDataSource(data={'t': t, 'x1': x1, 'x2': x2})

# 2. Tạo khung đồ thị
p = figure(title="STEM Viz: Tương tác Hệ lò xo kép", 
           width=800, height=400, x_range=[0, 20], y_range=[-2, 2])

p.line('t', 'x1', source=source, color="navy", line_width=3, legend_label="Vật 1")
p.line('t', 'x2', source=source, color="firebrick", line_width=3, legend_label="Vật 2")

# 3. Tạo Sliders (Thanh trượt)
# k: độ cứng, c: ma sát
k_slider = Slider(start=0.1, end=5.0, value=2.0, step=0.1, title="Độ cứng lò xo (k)")
c_slider = Slider(start=0.0, end=1.0, value=0.1, step=0.05, title="Hệ số ma sát (c)")

# 4. Javascript để cập nhật đồ thị tức thì (Chạy thẳng trên trình duyệt)
# Đoạn này mô phỏng lại phương trình vi phân bằng cách tính toán trực tiếp
callback = CustomJS(args=dict(source=source, k=k_slider, c=c_slider), code="""
    const data = source.data;
    const K = k.value;
    const C = c.value;
    const t = data['t'];
    const x1 = data['x1'];
    const x2 = data['x2'];
    
    // Giải xấp xỉ phương trình vi phân đơn giản để demo
    for (let i = 0; i < t.length; i++) {
        x1[i] = Math.exp(-C * t[i]) * Math.cos(Math.sqrt(K) * t[i]);
        x2[i] = 0.5 * Math.exp(-C * t[i]) * Math.cos(Math.sqrt(K + 1) * t[i]);
    }
    source.change.emit();
""")

k_slider.js_on_change('value', callback)
c_slider.js_on_change('value', callback)

# 5. Layout
layout = column(row(k_slider, c_slider), p)

show(layout)