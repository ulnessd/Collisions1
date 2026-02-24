import sys
import csv
import numpy as np
from collections import deque
from PySide6 import QtWidgets, QtCore, QtGui
import pyqtgraph as pg
from model import CollisionSystem

# --- Visual Config ---
PROJECTILE_COLOR = QtGui.QColor("#E74C3C")
ATOM_COLOR = QtGui.QColor("#3498DB")
SPRING_COLOR = QtGui.QColor("#95A5A6")
TRACE_COLOR_A = QtGui.QColor(231, 76, 60, 100)
TRACE_COLOR_B = QtGui.QColor(52, 152, 219, 100)


class SimulationCanvas(QtWidgets.QGraphicsView):
    def __init__(self, system):
        super().__init__()
        self.sys = system
        self.scene = QtWidgets.QGraphicsScene()
        self.setScene(self.scene)
        self.show_trajectories = False

        # Items
        self.proj_item = self.scene.addEllipse(0, 0, 0, 0, QtGui.QPen(QtCore.Qt.NoPen), QtGui.QBrush(PROJECTILE_COLOR))
        self.atomB_item = self.scene.addEllipse(0, 0, 0, 0, QtGui.QPen(QtCore.Qt.NoPen), QtGui.QBrush(ATOM_COLOR))
        self.atomC_item = self.scene.addEllipse(0, 0, 0, 0, QtGui.QPen(QtCore.Qt.NoPen), QtGui.QBrush(ATOM_COLOR))
        self.spring_item = self.scene.addLine(0, 0, 0, 0, QtGui.QPen(SPRING_COLOR, 3))

        # Traces
        self.trace_A = QtWidgets.QGraphicsPathItem()
        self.trace_A.setPen(QtGui.QPen(TRACE_COLOR_A, 2))
        self.scene.addItem(self.trace_A)

        self.trace_B = QtWidgets.QGraphicsPathItem()
        self.trace_B.setPen(QtGui.QPen(TRACE_COLOR_B, 2))
        self.scene.addItem(self.trace_B)

        self.trace_C = QtWidgets.QGraphicsPathItem()
        self.trace_C.setPen(QtGui.QPen(TRACE_COLOR_B, 2))
        self.scene.addItem(self.trace_C)

        self.path_history_A = deque(maxlen=500)
        self.path_history_B = deque(maxlen=500)
        self.path_history_C = deque(maxlen=500)

        self.scale(20, 20)
        self.setRenderHint(QtGui.QPainter.Antialiasing)
        self.setBackgroundBrush(QtGui.QColor("#ECF0F1"))

    def clear_traces(self):
        self.path_history_A.clear()
        self.path_history_B.clear()
        self.path_history_C.clear()
        self.trace_A.setPath(QtGui.QPainterPath())
        self.trace_B.setPath(QtGui.QPainterPath())
        self.trace_C.setPath(QtGui.QPainterPath())

    def update_scene(self):
        state = self.sys.get_state()

        def set_pos(item, center, radius):
            item.setRect(center[0] - radius, center[1] - radius, 2 * radius, 2 * radius)

        set_pos(self.proj_item, state.pos_A, self.sys.projectile.r)
        set_pos(self.atomB_item, state.pos_B, self.sys.target.r1)
        set_pos(self.atomC_item, state.pos_C, self.sys.target.r2)

        self.spring_item.setLine(state.pos_B[0], state.pos_B[1], state.pos_C[0], state.pos_C[1])

        # Spring Color Logic
        current_len = np.linalg.norm(state.pos_B - state.pos_C)
        strain = (current_len - self.sys.target.r_eq) / self.sys.target.r_eq
        strain = max(-0.5, min(0.5, strain))
        color = QtGui.QColor()
        if strain < 0:
            color.setRgb(int(abs(strain) * 510), 255 - int(abs(strain) * 510), 0)
        else:
            color.setRgb(0, 255 - int(strain * 510), int(strain * 510))
        pen = QtGui.QPen(color, 3);
        pen.setCosmetic(True)
        self.spring_item.setPen(pen)

        # Update Traces
        if self.show_trajectories:
            self.path_history_A.append(QtCore.QPointF(*state.pos_A))
            self.path_history_B.append(QtCore.QPointF(*state.pos_B))
            self.path_history_C.append(QtCore.QPointF(*state.pos_C))

            def make_path(points):
                path = QtGui.QPainterPath()
                if not points: return path
                path.moveTo(points[0])
                for p in list(points)[1:]: path.lineTo(p)
                return path

            self.trace_A.setPath(make_path(self.path_history_A))
            self.trace_B.setPath(make_path(self.path_history_B))
            self.trace_C.setPath(make_path(self.path_history_C))


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Elastic Collision: 3-Body Lab")
        self.resize(1600, 900)

        self.sim = CollisionSystem()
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
        h_play.addWidget(self.btn_pause);
        h_play.addWidget(self.btn_reset)

        h_speed = QtWidgets.QHBoxLayout()
        h_speed.addWidget(QtWidgets.QLabel("Speed:"))
        self.speed_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.speed_slider.setRange(1, 30);
        self.speed_slider.setValue(10)
        self.speed_slider.valueChanged.connect(self.update_speed)
        self.lbl_speed = QtWidgets.QLabel("1.0x")
        h_speed.addWidget(self.speed_slider);
        h_speed.addWidget(self.lbl_speed)

        self.chk_trace = QtWidgets.QCheckBox("Show Trajectories")
        self.chk_trace.stateChanged.connect(self.toggle_trace)
        self.btn_save = QtWidgets.QPushButton("Save Data to CSV")
        self.btn_save.clicked.connect(self.save_csv)

        l_play.addLayout(h_play);
        l_play.addLayout(h_speed)
        l_play.addWidget(self.chk_trace);
        l_play.addWidget(self.btn_save)
        grp_play.setLayout(l_play)

        # Helper for SpinBoxes
        def add_spin(layout, label, val, min_v, max_v, step, slot):
            row = QtWidgets.QHBoxLayout()
            lbl = QtWidgets.QLabel(label)
            sp = QtWidgets.QDoubleSpinBox()
            sp.setRange(min_v, max_v);
            sp.setSingleStep(step);
            sp.setValue(val)
            sp.valueChanged.connect(slot)
            row.addWidget(lbl);
            row.addWidget(sp)
            layout.addLayout(row)
            return sp

        # Parameters
        grp_A = QtWidgets.QGroupBox("Projectile A")
        l_A = QtWidgets.QVBoxLayout()
        self.sp_mA = add_spin(l_A, "Mass:", 1.0, 0.1, 100.0, 0.1, self.reset_simulation)
        self.sp_rA = add_spin(l_A, "Radius:", 0.5, 0.1, 5.0, 0.1, self.reset_simulation)
        self.sp_imp = add_spin(l_A, "Impact Y:", 0.5, -10.0, 10.0, 0.1, self.reset_simulation)
        grp_A.setLayout(l_A)

        grp_B = QtWidgets.QGroupBox("Target Atom B")
        l_B = QtWidgets.QVBoxLayout()
        self.sp_mB = add_spin(l_B, "Mass:", 1.0, 0.1, 100.0, 0.1, self.reset_simulation)
        self.sp_rB = add_spin(l_B, "Radius:", 0.5, 0.1, 5.0, 0.1, self.reset_simulation)
        grp_B.setLayout(l_B)

        grp_C = QtWidgets.QGroupBox("Target Atom C")
        l_C = QtWidgets.QVBoxLayout()
        self.sp_mC = add_spin(l_C, "Mass:", 1.0, 0.1, 100.0, 0.1, self.reset_simulation)
        self.sp_rC = add_spin(l_C, "Radius:", 0.5, 0.1, 5.0, 0.1, self.reset_simulation)
        grp_C.setLayout(l_C)

        grp_Bond = QtWidgets.QGroupBox("Bond")
        l_Bond = QtWidgets.QVBoxLayout()
        self.sp_req = add_spin(l_Bond, "Len (req):", 2.0, 0.5, 10.0, 0.1, self.reset_simulation)
        self.sp_k = add_spin(l_Bond, "Spring k:", 10.0, 0.1, 500.0, 1.0, self.reset_simulation)
        self.sp_ang = add_spin(l_Bond, "Angle:", 90.0, 0.0, 360.0, 5.0, self.reset_simulation)
        grp_Bond.setLayout(l_Bond)

        control_layout.addWidget(grp_play)
        control_layout.addWidget(grp_A)
        control_layout.addWidget(grp_B)
        control_layout.addWidget(grp_C)
        control_layout.addWidget(grp_Bond)
        control_layout.addStretch()
        scroll.setWidget(control_widget)

        # ================= PANEL 2: CANVAS =================
        self.canvas = SimulationCanvas(self.sim)

        # ================= PANEL 3: GRAPHS (Right) =================
        right_panel = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right_panel)
        right_panel.setFixedWidth(550)

        # --- Top Half: Gauges ---
        gauges_layout = QtWidgets.QHBoxLayout()

        # Gauge 1: Phase Space
        self.phase_plot = pg.PlotWidget(title="Vib. Phase Space")
        self.phase_plot.setLabel('left', 'Momentum', units='kg m/s')
        self.phase_plot.setLabel('bottom', 'Displacement', units='m')
        self.phase_curve = self.phase_plot.plot(pen='y')
        self.phase_data_x = []
        self.phase_data_y = []

        # Gauge 2: Energy Bar
        self.bar_plot = pg.PlotWidget(title="Inst. Energy Dist.")
        self.bar_item = pg.BarGraphItem(x=[1, 2, 3, 4], height=[0, 0, 0, 0], width=0.6, brush='b')
        self.bar_plot.addItem(self.bar_item)
        self.bar_plot.getAxis('bottom').setTicks([[(1, 'Proj'), (2, 'Trans'), (3, 'Rot'), (4, 'Vib')]])

        gauges_layout.addWidget(self.phase_plot)
        gauges_layout.addWidget(self.bar_plot)

        # --- Bottom Half: Strip Chart ---
        self.strip_chart = pg.PlotWidget(title="Energy History (Time Series)")
        self.strip_chart.addLegend(offset=(30, 30))
        self.strip_chart.setLabel('left', 'Energy (J)')
        self.strip_chart.setLabel('bottom', 'Time (s)')

        # Strip Chart Curves
        self.curve_tot = self.strip_chart.plot(pen=pg.mkPen('k', width=2), name="Total")
        self.curve_keA = self.strip_chart.plot(pen=pg.mkPen('r', width=1), name="KE A")
        self.curve_vib_avg = self.strip_chart.plot(pen=pg.mkPen('g', width=2), name="Vib(Avg)")
        self.curve_rot_avg = self.strip_chart.plot(pen=pg.mkPen((255, 140, 0), width=2), name="Rot(Avg)")

        right_layout.addLayout(gauges_layout, stretch=1)
        right_layout.addWidget(self.strip_chart, stretch=2)

        # Build Main Layout
        main_layout.addWidget(scroll)
        main_layout.addWidget(self.canvas, stretch=1)
        main_layout.addWidget(right_panel)

        # Buffers
        self.plot_len = 500
        self.history = {k: deque(maxlen=self.plot_len) for k in ['t', 'tot', 'kA', 'vA', 'rA']}
        self.avg_window_vib = deque()
        self.avg_window_rot = deque()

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
                writer.writerow(["Time", "Total_E", "KE_A", "KE_B", "KE_C",
                                 "Vib_Inst", "Vib_Avg", "Rot_Inst", "Rot_Avg"])
                writer.writerows(self.data_log)
            print(f"Saved {len(self.data_log)} rows to {path}")
        except Exception as e:
            print(f"Error saving CSV: {e}")

    def reset_simulation(self):
        self.sim = CollisionSystem()

        # Apply Params
        self.sim.projectile.m = self.sp_mA.value()
        self.sim.projectile.r = self.sp_rA.value()
        self.sim.projectile.pos = np.array([-15.0, self.sp_imp.value()])

        self.sim.target.m1 = self.sp_mB.value()
        self.sim.target.r1 = self.sp_rB.value()
        self.sim.target.m2 = self.sp_mC.value()
        self.sim.target.r2 = self.sp_rC.value()

        self.sim.target.k = self.sp_k.value()
        self.sim.target.r_eq = self.sp_req.value()

        # Re-calc derived
        self.sim.target.total_mass = self.sim.target.m1 + self.sim.target.m2
        self.sim.target.reduced_mass = (self.sim.target.m1 * self.sim.target.m2) / self.sim.target.total_mass
        self.sim.target.vib_freq = np.sqrt(self.sim.target.k / self.sim.target.reduced_mass)
        self.sim.target.theta = np.radians(self.sp_ang.value())

        # Clear Data
        self.data_log = []
        for d in self.history.values(): d.clear()
        self.avg_window_vib.clear()
        self.avg_window_rot.clear()
        self.phase_data_x = []
        self.phase_data_y = []
        self.phase_curve.setData([], [])
        self.canvas.clear_traces()
        if hasattr(self, 'canvas'): self.canvas.sys = self.sim

    def game_loop(self):
        if self.is_paused: return
        dt = 0.016 * self.sim_speed

        # TIME UPDATE FIX:
        self.sim.time += dt  # <--- Critical Fix for Time Axis

        t_coll = self.sim.predict_collision_time(max_lookahead=dt)
        if t_coll is not None and t_coll <= dt:
            self.sim.projectile.pos += self.sim.projectile.vel * t_coll
            self.sim.target.advance(t_coll)
            self.sim.resolve_collision()
            rem = dt - t_coll
            self.sim.projectile.pos += self.sim.projectile.vel * rem
            self.sim.target.advance(rem)
        else:
            self.sim.projectile.pos += self.sim.projectile.vel * dt
            self.sim.target.advance(dt)

        self.canvas.update_scene()
        self.update_graphs()

    def update_graphs(self):
        st = self.sim.get_state()

        # Calc Energies
        kA = 0.5 * self.sim.projectile.m * np.sum(st.vel_A ** 2)
        kB = 0.5 * self.sim.target.m1 * np.sum(st.vel_B ** 2)
        kC = 0.5 * self.sim.target.m2 * np.sum(st.vel_C ** 2)

        # Inst. Rot (Rigid Model for Bar Chart)
        (pB, vB), (pC, vC) = self.sim.target.get_atom_states_at(0)
        r_B = pB - self.sim.target.pos_cm
        r_C = pC - self.sim.target.pos_cm
        v_B_rel = vB - self.sim.target.vel_cm
        v_C_rel = vC - self.sim.target.vel_cm
        L_scalar = (np.cross(r_B, self.sim.target.m1 * v_B_rel) +
                    np.cross(r_C, self.sim.target.m2 * v_C_rel))
        I_eq = self.sim.target.reduced_mass * (self.sim.target.r_eq ** 2)
        ke_rot_rigid = (L_scalar ** 2) / (2 * I_eq)

        # Inst. Vib (Remainder)
        pe_spring = st.pe_target_vib
        ke_trans = st.ke_target_trans
        total_internal_E = (0.5 * self.sim.target.m1 * np.sum(vB ** 2) +
                            0.5 * self.sim.target.m2 * np.sum(vC ** 2) + pe_spring) - ke_trans
        ke_vib_rigid = total_internal_E - ke_rot_rigid

        # Update Gauges
        # 1. Phase Space
        r_curr = np.linalg.norm(st.pos_B - st.pos_C)
        displacement = r_curr - self.sim.target.r_eq
        v_vib_scalar = -self.sim.target.vib_amp * self.sim.target.vib_freq * np.sin(self.sim.target.vib_phase)
        self.phase_data_x.append(displacement)
        self.phase_data_y.append(v_vib_scalar)
        if len(self.phase_data_x) > 200:
            self.phase_data_x.pop(0)
            self.phase_data_y.pop(0)
        self.phase_curve.setData(self.phase_data_x, self.phase_data_y)

        # 2. Bar Chart
        self.bar_item.setOpts(height=[kA, ke_trans, ke_rot_rigid, ke_vib_rigid])

        # --- Cycle Averaging for Strip Chart ---
        period = 2 * np.pi / self.sim.target.vib_freq
        dt_frame = 0.016 * self.sim_speed
        win_size = int(period / dt_frame) if dt_frame > 0 else 1
        win_size = max(5, win_size)

        # Use Inst values for averaging
        rI = st.ke_target_rot_inst
        vI = st.ke_target_vib_inst + st.pe_target_vib

        self.avg_window_vib.append(vI)
        self.avg_window_rot.append(rI)
        if len(self.avg_window_vib) > win_size: self.avg_window_vib.popleft()
        if len(self.avg_window_rot) > win_size: self.avg_window_rot.popleft()

        vA = sum(self.avg_window_vib) / len(self.avg_window_vib)
        rA = sum(self.avg_window_rot) / len(self.avg_window_rot)
        tot = kA + ke_trans + rA + vA  # Approx total using avgs

        # Update History Buffers
        self.history['t'].append(st.time)
        self.history['tot'].append(tot)
        self.history['kA'].append(kA)
        self.history['vA'].append(vA)
        self.history['rA'].append(rA)

        # Log Data
        self.data_log.append([st.time, tot, kA, kB, kC, vI, vA, rI, rA])

        # Update Strip Chart
        t_data = list(self.history['t'])
        self.curve_tot.setData(t_data, list(self.history['tot']))
        self.curve_keA.setData(t_data, list(self.history['kA']))
        self.curve_vib_avg.setData(t_data, list(self.history['vA']))
        self.curve_rot_avg.setData(t_data, list(self.history['rA']))


if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())