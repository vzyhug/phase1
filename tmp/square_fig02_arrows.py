from pathlib import Path
p=Path('scripts/fig02_u_layout.py');s=p.read_text(encoding='utf-8')
s=s.replace('def u_arrow(ax, start, end, *, width=1.25):','def u_arrow(ax, start, end, *, width=1.0):')
s=s.replace('[MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4]', '[MplPath.MOVETO, MplPath.LINETO, MplPath.LINETO, MplPath.LINETO]')
s=s.replace('linewidth=width, color=INK, zorder=2,\n                                shrinkA=0, shrinkB=0)', 'linewidth=width, color=INK, zorder=2,\n                                joinstyle="miter", capstyle="butt",\n                                shrinkA=0, shrinkB=0)')
p.write_text(s,encoding='utf-8')
p=Path('scripts/build_colab_fig02_architecture_notebook.py');s=p.read_text(encoding='utf-8').replace('Mũi tên đen cong tạo luồng chữ U','Mũi tên đen gấp khúc vuông góc tạo luồng chữ U');p.write_text(s,encoding='utf-8')
