import sys
import csv
import numpy as np
from collections import deque
from PyQt6 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg
from model3 import CollisionSystem3D

# --- Visual Config ---
PROJECTILE_COLOR = QtGui.QColor(231, 76, 60) # #E74C3C
ATOM_COLOR = QtGui.QColor(52, 152, 219) # #3498DB
BOND_COLOR = QtGui.QColor(149, 165, 166) # #95A5A6
TRACE_COLOR_A = QtGui.QColor(231, 76, 60, 100)
TRACE_COLOR_TARGET = QtGui.QColor(52, 152, 219, 100)

class Canvas2DProjection(QtWidgets.QGraphicsView):
    """
    Renders a 3D state onto a 2D 
    orthographic projection (looking down the Z axis).
    """
    def __init__(self, system):
        super().__init__()
        self.sys = system
        self.scene = QtWidgets.QGraphicsScene()
        self.setScene(self.scene)
        self.show_trajectories = False

        # Items
        self.proj_item = self.scene.addEllipse(0, 0, 0, 0, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(PROJECTILE_COLOR))
        self.atomB_item = self.scene.addEllipse(0, 0, 0, 0, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(ATOM_COLOR))
        self.atomC_item = self.scene.addEllipse(0, 0, 0, 0, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(ATOM_COLOR))
        self.atomD_item = self.scene.addEllipse(0, 0, 0, 0, QtGui.QPen(QtCore.Qt.PenStyle.NoPen), QtGui.QBrush(ATOM_COLOR))
        
        # 2 Bonds
        self.bond1_item = self.scene.addLine(0, 0, 0, 0, QtGui.QPen(BOND_COLOR, 3))
        self.bond2_item = self.scene.addLine(0, 0, 0, 0, QtGui.QPen(BOND_COLOR, 3))

        # Traces
        self.trace_A = QtWidgets.QGraphicsPathItem()
        self.trace_A.setPen(QtGui.QPen(TRACE_COLOR_A, 2))
        self.scene.addItem(self.trace_A)

        self.trace_B = QtWidgets.QGraphicsPathItem()
        self.trace_B.setPen(QtGui.QPen(TRACE_COLOR_TARGET, 2))
        self.scene.addItem(self.trace_B)

        self.trace_C = QtWidgets.QGraphicsPathItem()
        self.trace_C.setPen(QtGui.QPen(TRACE_COLOR_TARGET, 2))
        self.scene.addItem(self.trace_C)
        
        self.trace_D = QtWidgets.QGraphicsPathItem()
        self.trace_D.setPen(QtGui.QPen(TRACE_COLOR_TARGET, 2))
        self.scene.addItem(self.trace_D)

        self.path_history_A = deque(maxlen=500)
        self.path_history_B = deque(maxlen=500)
        self.path_history_C = deque(maxlen=500)
        self.path_history_D = deque(maxlen=500)

        self.scale(20, 20)
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.setBackgroundBrush(QtGui.QColor("#ECF0F1"))

    def clear_traces(self):
        self.path_history_A.clear()
        self.path_history_B.clear()
        self.path_history_C.clear()
        self.path_history_D.clear()
        self.trace_A.setPath(QtGui.QPainterPath())
        self.trace_B.setPath(QtGui.QPainterPath())
        self.trace_C.setPath(QtGui.QPainterPath())
        self.trace_D.setPath(QtGui.QPainterPath())

    def update_scene(self):
        state = self.sys.get_state()

        # Projection function (ignore Z)
        def set_pos(item, center_3d, radius):
            x, y = center_3d[0], center_3d[1]
            item.setRect(x - radius, y - radius, 2 * radius, 2 * radius)

        set_pos(self.proj_item, state.pos_A, self.sys.projectile.r)
        
        pB = state.pos_Target[0]
        pC = state.pos_Target[1] # Central
        pD = state.pos_Target[2]
        
        t_atoms = self.sys.target.atoms
        set_pos(self.atomB_item, pB, t_atoms[0].r)
        set_pos(self.atomC_item, pC, t_atoms[1].r)
        set_pos(self.atomD_item, pD, t_atoms[2].r)

        self.bond1_item.setLine(pC[0], pC[1], pB[0], pB[1])
        self.bond2_item.setLine(pC[0], pC[1], pD[0], pD[1])

        # Update Traces
        if self.show_trajectories:
            self.path_history_A.append(QtCore.QPointF(state.pos_A[0], state.pos_A[1]))
            self.path_history_B.append(QtCore.QPointF(pB[0], pB[1]))
            self.path_history_C.append(QtCore.QPointF(pC[0], pC[1]))
            self.path_history_D.append(QtCore.QPointF(pD[0], pD[1]))

            def make_path(points):
                path = QtGui.QPainterPath()
                if not points: return path
                path.moveTo(points[0])
                for p in list(points)[1:]: path.lineTo(p)
                return path

            self.trace_A.setPath(make_path(self.path_history_A))
            self.trace_B.setPath(make_path(self.path_history_B))
            self.trace_C.setPath(make_path(self.path_history_C))
            self.trace_D.setPath(make_path(self.path_history_D))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("3D Elastic Collision: Triatomic Lab (2D UI Fallback)")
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
        self.speed_slider.setRange(1, 40)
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
        self.canvas = Canvas2DProjection(self.sim)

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
        self.sim.projectile.vel = np.array([10.0, 0.0, 0.0])

        # Construct target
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
        
        # Super-sampled integration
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
