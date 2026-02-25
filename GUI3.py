import sys
import csv
import numpy as np
from collections import deque
from PyQt6 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg

# Configure PyQtGraph to use a compatible OpenGL profile before importing pyqtgraph.opengl
pg.setConfigOption('antialias', True)

import pyqtgraph.opengl as gl
from model3 import CollisionSystem3D

# Fix for some Linux Wayland/X11 mixed environments
import os
if "QT_QPA_PLATFORM" not in os.environ:
    os.environ["QT_QPA_PLATFORM"] = "xcb"

# Required for PyOpenGL in PyQt6 on Linux to prevent ES context fallbacks
fmt = QtGui.QSurfaceFormat()
fmt.setVersion(3, 3)
fmt.setProfile(QtGui.QSurfaceFormat.OpenGLContextProfile.CoreProfile)
fmt.setRenderableType(QtGui.QSurfaceFormat.RenderableType.OpenGL) # Specifically ask for Desktop OpenGL, not ES
QtGui.QSurfaceFormat.setDefaultFormat(fmt)

# --- Visual Config ---
PROJECTILE_COLOR = (0.9, 0.3, 0.24, 1.0) # #E74C3C
ATOM_COLOR = (0.2, 0.6, 0.86, 1.0) # #3498DB
BOND_COLOR = (0.58, 0.65, 0.65, 1.0) # #95A5A6
TRACE_COLOR_A = (0.9, 0.3, 0.24, 0.4) 
TRACE_COLOR_TARGET = (0.2, 0.6, 0.86, 0.4)

class SimulationCanvas3D(gl.GLViewWidget):
    def __init__(self, system):
        super().__init__()
        self.sys = system
        self.show_trajectories = False
        
        self.setCameraPosition(distance=40, elevation=30, azimuth=45)
        
        # Grid
        g = gl.GLGridItem()
        g.setSize(50, 50)
        g.setSpacing(5, 5)
        self.addItem(g)
        
        # Items - Atoms
        md = gl.MeshData.sphere(rows=10, cols=20)
        self.proj_item = gl.GLMeshItem(meshdata=md, smooth=True, color=PROJECTILE_COLOR, shader='balloon')
        self.atomB_item = gl.GLMeshItem(meshdata=md, smooth=True, color=ATOM_COLOR, shader='balloon')
        self.atomC_item = gl.GLMeshItem(meshdata=md, smooth=True, color=ATOM_COLOR, shader='balloon')
        self.atomD_item = gl.GLMeshItem(meshdata=md, smooth=True, color=ATOM_COLOR, shader='balloon')
        
        self.addItem(self.proj_item)
        self.addItem(self.atomB_item)
        self.addItem(self.atomC_item)
        self.addItem(self.atomD_item)
        
        # Items - Bonds
        self.bond_pts = np.zeros((4, 3)) # C-B and C-D
        self.bonds_item = gl.GLLinePlotItem(pos=self.bond_pts, color=BOND_COLOR, width=3.0, antialias=True, mode='lines')
        self.addItem(self.bonds_item)
        
        # Traces
        self.trace_pts_A = np.zeros((0, 3))
        self.trace_pts_B = np.zeros((0, 3))
        self.trace_pts_C = np.zeros((0, 3))
        self.trace_pts_D = np.zeros((0, 3))
        
        self.trace_item_A = gl.GLLinePlotItem(pos=self.trace_pts_A, color=TRACE_COLOR_A, width=1.5, antialias=True)
        self.trace_item_B = gl.GLLinePlotItem(pos=self.trace_pts_B, color=TRACE_COLOR_TARGET, width=1.5, antialias=True)
        self.trace_item_C = gl.GLLinePlotItem(pos=self.trace_pts_C, color=TRACE_COLOR_TARGET, width=1.5, antialias=True)
        self.trace_item_D = gl.GLLinePlotItem(pos=self.trace_pts_D, color=TRACE_COLOR_TARGET, width=1.5, antialias=True)
        
        self.addItem(self.trace_item_A)
        self.addItem(self.trace_item_B)
        self.addItem(self.trace_item_C)
        self.addItem(self.trace_item_D)
        
        self.path_history_A = deque(maxlen=200)
        self.path_history_B = deque(maxlen=200)
        self.path_history_C = deque(maxlen=200)
        self.path_history_D = deque(maxlen=200)

    def clear_traces(self):
        self.path_history_A.clear()
        self.path_history_B.clear()
        self.path_history_C.clear()
        self.path_history_D.clear()
        
        empty_pts = np.zeros((0, 3))
        self.trace_item_A.setData(pos=empty_pts)
        self.trace_item_B.setData(pos=empty_pts)
        self.trace_item_C.setData(pos=empty_pts)
        self.trace_item_D.setData(pos=empty_pts)

    def update_scene(self):
        state = self.sys.get_state()
        
        # Update Atom Positions
        self.proj_item.resetTransform()
        self.proj_item.scale(self.sys.projectile.r, self.sys.projectile.r, self.sys.projectile.r)
        self.proj_item.translate(*state.pos_A)
        
        # Target Atoms (B, C, D)
        t_atoms = self.sys.target.atoms
        items = [self.atomB_item, self.atomC_item, self.atomD_item]
        
        for atom, item, pos in zip(t_atoms, items, state.pos_Target):
            item.resetTransform()
            item.scale(atom.r, atom.r, atom.r)
            item.translate(*pos)
            
        # Update Bonds
        pos_B = state.pos_Target[0]
        pos_C = state.pos_Target[1] # Central
        pos_D = state.pos_Target[2]
        
        # Lines: C to B, C to D
        self.bond_pts[0] = pos_C
        self.bond_pts[1] = pos_B
        self.bond_pts[2] = pos_C
        self.bond_pts[3] = pos_D
        self.bonds_item.setData(pos=self.bond_pts)
        
        # Update Traces
        if self.show_trajectories:
            self.path_history_A.append(state.pos_A)
            self.path_history_B.append(pos_B)
            self.path_history_C.append(pos_C)
            self.path_history_D.append(pos_D)
            
            if len(self.path_history_A) > 1:
                self.trace_item_A.setData(pos=np.array(self.path_history_A))
                self.trace_item_B.setData(pos=np.array(self.path_history_B))
                self.trace_item_C.setData(pos=np.array(self.path_history_C))
                self.trace_item_D.setData(pos=np.array(self.path_history_D))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D Elastic Collision: Triatomic Lab")
        self.resize(1600, 900)

        self.sim = CollisionSystem3D()
        self.is_paused = False
        self.sim_speed = 1.0
        self.data_log = []

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        main_layout = QtWidgets.QHBoxLayout(central)

        # ================= PANEL 1: CONTROLS (Left) =================
        scroll = QtWidgets.QScrollArea()
        scroll.setFixedWidth(320)
        scroll.setWidgetResizable(True)
        control_widget = QtWidgets.QWidget()
        control_layout = QtWidgets.QVBoxLayout(control_widget)

        # --- Playback ---
        grp_play = QtWidgets.QGroupBox("Control")
        l_play = QtWidgets.QVBoxLayout()
        h_play = QtWidgets.QHBoxLayout()
        self.btn_pause = QtWidgets.QPushButton("Pause")
        self.btn_pause.setCheckable(True)
        self.btn_pause.clicked.connect(self.toggle_pause)
        self.btn_reset = QtWidgets.QPushButton("Reset")
        self.btn_reset.clicked.connect(self.reset_simulation)
        h_play.addWidget(self.btn_pause)
        h_play.addWidget(self.btn_reset)

        h_speed = QtWidgets.QHBoxLayout()
        h_speed.addWidget(QtWidgets.QLabel("Speed:"))
        self.speed_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.speed_slider.setRange(1, 30)
        self.speed_slider.setValue(10)
        self.speed_slider.valueChanged.connect(self.update_speed)
        self.lbl_speed = QtWidgets.QLabel("1.0x")
        h_speed.addWidget(self.speed_slider)
        h_speed.addWidget(self.lbl_speed)

        self.chk_trace = QtWidgets.QCheckBox("Show Trajectories")
        self.chk_trace.stateChanged.connect(self.toggle_trace)
        self.btn_save = QtWidgets.QPushButton("Save Data to CSV")
        self.btn_save.clicked.connect(self.save_csv)

        l_play.addLayout(h_play)
        l_play.addLayout(h_speed)
        l_play.addWidget(self.chk_trace)
        l_play.addWidget(self.btn_save)
        grp_play.setLayout(l_play)

        # Helper for SpinBoxes
        def add_spin(layout, label, val, min_v, max_v, step, slot):
            row = QtWidgets.QHBoxLayout()
            lbl = QtWidgets.QLabel(label)
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(min_v, max_v)
            sp.setSingleStep(step)
            sp.setValue(val)
            sp.valueChanged.connect(slot)
            row.addWidget(lbl)
            row.addWidget(sp)
            layout.addLayout(row)
            return sp

        # Parameters
        grp_A = QtWidgets.QGroupBox("Projectile A")
        l_A = QtWidgets.QVBoxLayout()
        self.sp_mA = add_spin(l_A, "Mass:", 1.0, 0.1, 100.0, 0.1, self.reset_simulation)
        self.sp_rA = add_spin(l_A, "Radius:", 0.5, 0.1, 5.0, 0.1, self.reset_simulation)
        
        # 3D Impact point
        self.sp_imp_y = add_spin(l_A, "Impact Y:", 1.0, -10.0, 10.0, 0.1, self.reset_simulation)
        self.sp_imp_z = add_spin(l_A, "Impact Z:", 0.5, -10.0, 10.0, 0.1, self.reset_simulation)
        grp_A.setLayout(l_A)

        grp_T = QtWidgets.QGroupBox("Target Atoms (Mass/Radius)")
        l_T = QtWidgets.QVBoxLayout()
        self.sp_mB = add_spin(l_T, "Side Mass:", 1.0, 0.1, 100.0, 0.1, self.reset_simulation)
        self.sp_mC = add_spin(l_T, "Center Mass:", 1.0, 0.1, 100.0, 0.1, self.reset_simulation)
        self.sp_r  = add_spin(l_T, "Radii:", 0.5, 0.1, 5.0, 0.1, self.reset_simulation)
        grp_T.setLayout(l_T)

        grp_Bond = QtWidgets.QGroupBox("Molecular Bonds")
        l_Bond = QtWidgets.QVBoxLayout()
        self.sp_req = add_spin(l_Bond, "Bond Len:", 2.0, 0.5, 10.0, 0.1, self.reset_simulation)
        self.sp_kb = add_spin(l_Bond, "Spring kb:", 100.0, 0.1, 1000.0, 10.0, self.reset_simulation)
        self.sp_ang = add_spin(l_Bond, "Eq. Angle (deg):", 104.5, 0.0, 180.0, 1.0, self.reset_simulation)
        self.sp_ka = add_spin(l_Bond, "Angle k_theta:", 50.0, 0.0, 1000.0, 5.0, self.reset_simulation)
        grp_Bond.setLayout(l_Bond)

        control_layout.addWidget(grp_play)
        control_layout.addWidget(grp_A)
        control_layout.addWidget(grp_T)
        control_layout.addWidget(grp_Bond)
        control_layout.addStretch()
        scroll.setWidget(control_widget)

        # ================= PANEL 2: CANVAS =================
        self.canvas = SimulationCanvas3D(self.sim)

        # ================= PANEL 3: GRAPHS (Right) =================
        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_panel)
        right_panel.setFixedWidth(550)

        # Gauge 2: Energy Bar
        self.bar_plot = pg.PlotWidget(title="Inst. Energy Dist.")
        self.bar_item = pg.BarGraphItem(x=[1, 2, 3, 4, 5], height=[0, 0, 0, 0, 0], width=0.6, brush='b')
        self.bar_plot.addItem(self.bar_item)
        self.bar_plot.getAxis('bottom').setTicks([[(1, 'Proj'), (2, 'Trans'), (3, 'Rot'), (4, 'Vib'), (5, 'PE')]])

        # --- Bottom Half: Strip Chart ---
        self.strip_chart = pg.PlotWidget(title="Energy History (Time Series)")
        self.strip_chart.addLegend(offset=(30, 30))
        self.strip_chart.setLabel('left', 'Energy (J)')
        self.strip_chart.setLabel('bottom', 'Time (s)')

        # Strip Chart Curves
        self.curve_tot = self.strip_chart.plot(pen=pg.mkPen('k', width=2), name="Total")
        self.curve_keA = self.strip_chart.plot(pen=pg.mkPen('r', width=1), name="KE Proj")
        self.curve_vib = self.strip_chart.plot(pen=pg.mkPen('g', width=2), name="Int KVib")
        self.curve_pe = self.strip_chart.plot(pen=pg.mkPen('c', width=2), name="PE Vib")
        self.curve_rot = self.strip_chart.plot(pen=pg.mkPen((255, 140, 0), width=2), name="Int Rot")

        right_layout.addWidget(self.bar_plot, stretch=1)
        right_layout.addWidget(self.strip_chart, stretch=2)

        # Build Main Layout
        main_layout.addWidget(scroll)
        main_layout.addWidget(self.canvas, stretch=1)
        main_layout.addWidget(right_panel)

        # Buffers
        self.plot_len = 500
        self.history = {k: deque(maxlen=self.plot_len) for k in ['t', 'tot', 'kA', 'vA', 'rA', 'pe']}

        # Timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.game_loop)
        self.timer.start(16)

        self.reset_simulation()

    def toggle_pause(self):
        self.is_paused = self.btn_pause.isChecked()
        self.btn_pause.setText("Resume" if self.is_paused else "Pause")

    def update_speed(self):
        self.sim_speed = self.speed_slider.value() / 10.0
        self.lbl_speed.setText(f"{self.sim_speed:.1f}x")

    def toggle_trace(self):
        self.canvas.show_trajectories = self.chk_trace.isChecked()
        if not self.canvas.show_trajectories:
            self.canvas.clear_traces()

    def save_csv(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save Data", "", "CSV Files (*.csv)")
        if not path: return
        try:
            with open(path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["Time", "Total_E", "KE_Proj", "KE_Trans", "KE_Rot", "KE_Vib", "PE_Vib"])
                writer.writerows(self.data_log)
            print(f"Saved {len(self.data_log)} rows to {path}")
        except Exception as e:
            print(f"Error saving CSV: {e}")

    def reset_simulation(self):
        # Read Params
        mA = self.sp_mA.value()
        rA = self.sp_rA.value()
        imp_y = self.sp_imp_y.value()
        imp_z = self.sp_imp_z.value()
        
        m_side = self.sp_mB.value()
        m_center = self.sp_mC.value()
        rad = self.sp_r.value()
        
        req = self.sp_req.value()
        kb = self.sp_kb.value()
        ang_rad = np.radians(self.sp_ang.value())
        ka = self.sp_ka.value()

        # Re-initialize System
        self.sim = CollisionSystem3D()
        
        # Apply Params
        self.sim.projectile.m = mA
        self.sim.projectile.r = rA
        self.sim.projectile.pos = np.array([-15.0, imp_y, imp_z])
        self.sim.projectile.vel = np.array([10.0, 0.0, 0.0]) # Always shoot along X

        # We construct the target with the user variables
        from model3 import TriatomicTarget
        self.sim.target = TriatomicTarget(m1=m_side, m2=m_center, m3=m_side,
                                          r1=rad, r2=rad, r3=rad, 
                                          k_bond=kb, k_angle=ka, 
                                          req_b1=req, req_b2=req, theta_eq=ang_rad)

        # Clear Data
        self.data_log = []
        for d in self.history.values(): d.clear()
        self.canvas.clear_traces()
        if hasattr(self, 'canvas'): 
            self.canvas.sys = self.sim

    def game_loop(self):
        if self.is_paused: return
        
        # We take multiple small steps per frame for MD stability
        dt_frame = 0.016 * self.sim_speed
        substeps = 10
        dt_sub = dt_frame / substeps
        
        for _ in range(substeps):
            self.sim.step_verlet(dt_sub)

        self.canvas.update_scene()
        self.update_graphs()

    def update_graphs(self):
        st = self.sim.get_state()

        # Update Gauges
        kA = 0.5 * self.sim.projectile.m * np.linalg.norm(self.sim.projectile.vel)**2
        
        # Bar Chart
        self.bar_item.setOpts(height=[kA, st.ke_target_trans, st.ke_target_rot_inst, st.ke_target_vib_inst, st.pe_target_vib])

        # Update History Buffers
        self.history['t'].append(st.time)
        self.history['tot'].append(st.total_energy)
        self.history['kA'].append(kA)
        self.history['vA'].append(st.ke_target_vib_inst)
        self.history['rA'].append(st.ke_target_rot_inst)
        self.history['pe'].append(st.pe_target_vib)

        # Log Data
        self.data_log.append([st.time, st.total_energy, kA, st.ke_target_trans, st.ke_target_rot_inst, st.ke_target_vib_inst, st.pe_target_vib])

        # Update Strip Chart
        t_data = list(self.history['t'])
        self.curve_tot.setData(t_data, list(self.history['tot']))
        self.curve_keA.setData(t_data, list(self.history['kA']))
        self.curve_vib.setData(t_data, list(self.history['vA']))
        self.curve_rot.setData(t_data, list(self.history['rA']))
        self.curve_pe.setData(t_data, list(self.history['pe']))

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
