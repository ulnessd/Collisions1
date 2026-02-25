import numpy as np

class Particle:
    def __init__(self, mass, radius, pos, vel):
        self.m = mass
        self.r = radius
        self.pos = np.array(pos, dtype=float)
        self.vel = np.array(vel, dtype=float)
        self.force = np.zeros(3, dtype=float)

class TriatomicTarget:
    def __init__(self, m1, m2, m3, r1, r2, r3, k_bond, k_angle, req_b1, req_b2, theta_eq):
        """
        Triatomic target molecule (Atoms B, C, D where C is central).
        m1, r1: Atom B (Left)
        m2, r2: Atom C (Central)
        m3, r3: Atom D (Right)
        k_bond: harmonic bond spring constant (assumed same for both bonds for simplicity, or can be separated)
        k_angle: harmonic angle spring constant
        req_b1: equilibrium bond length C-B
        req_b2: equilibrium bond length C-D
        theta_eq: equilibrium angle B-C-D in radians
        """
        self.m1 = m1
        self.m2 = m2
        self.m3 = m3
        self.r1 = r1
        self.r2 = r2
        self.r3 = r3
        
        self.k_bond = k_bond
        self.k_angle = k_angle
        self.req_b1 = req_b1
        self.req_b2 = req_b2
        self.theta_eq = theta_eq
        
        self.total_mass = self.m1 + self.m2 + self.m3
        
        # Initialize atoms (C is central, B is left, D is right)
        # We'll set them up in the x-y plane initially, centered at origin
        pos_C = np.array([0.0, 0.0, 0.0])
        pos_B = np.array([-req_b1 * np.sin(theta_eq/2), req_b1 * np.cos(theta_eq/2), 0.0])
        pos_D = np.array([req_b2 * np.sin(theta_eq/2), req_b2 * np.cos(theta_eq/2), 0.0])
        
        self.atoms = [
            Particle(m1, r1, pos_B, [0, 0, 0]),
            Particle(m2, r2, pos_C, [0, 0, 0]),
            Particle(m3, r3, pos_D, [0, 0, 0])
        ]
        
    def get_com(self):
        com = np.zeros(3)
        for a in self.atoms:
            com += a.m * a.pos
        return com / self.total_mass
    
    def get_vel_com(self):
        vcom = np.zeros(3)
        for a in self.atoms:
            vcom += a.m * a.vel
        return vcom / self.total_mass

    def compute_internal_forces(self):
        # Reset forces
        for a in self.atoms:
            a.force.fill(0.0)
            
        atomB = self.atoms[0]
        atomC = self.atoms[1] # Central
        atomD = self.atoms[2]
        
        # 1. Bond Forces (Harmonic)
        # Vector from C to B
        rCB = atomB.pos - atomC.pos
        dCB = np.linalg.norm(rCB)
        if dCB > 0:
            force_mag1 = -self.k_bond * (dCB - self.req_b1)
            f_B = force_mag1 * (rCB / dCB)
            atomB.force += f_B
            atomC.force -= f_B
            
        # Vector from C to D
        rCD = atomD.pos - atomC.pos
        dCD = np.linalg.norm(rCD)
        if dCD > 0:
            force_mag2 = -self.k_bond * (dCD - self.req_b2)
            f_D = force_mag2 * (rCD / dCD)
            atomD.force += f_D
            atomC.force -= f_D
            
        # 2. Angle Force (Harmonic)
        # U = 0.5 * k_angle * (theta - theta_eq)^2
        # Force = - dU/dx
        if dCB > 0 and dCD > 0:
            dot_prod = np.dot(rCB, rCD)
            cos_theta = dot_prod / (dCB * dCD)
            # Clip for numerical stability
            cos_theta = max(-1.0, min(1.0, cos_theta))
            theta = np.arccos(cos_theta)
            
            # Torque magnitude
            tau = -self.k_angle * (theta - self.theta_eq)
            
            # Gradients of theta with respect to atom positions
            # Let e1 = rCB / dCB, e2 = rCD / dCD
            e1 = rCB / dCB
            e2 = rCD / dCD
            
            sin_theta = np.sin(theta)
            if sin_theta > 1e-6:
                # Grad wrt B
                grad_theta_B = (cos_theta * e1 - e2) / (dCB * sin_theta)
                # Grad wrt D
                grad_theta_D = (cos_theta * e2 - e1) / (dCD * sin_theta)
                # Grad wrt C (Central)
                grad_theta_C = - (grad_theta_B + grad_theta_D)
                
                # U = 0.5 * k_theta * (theta - theta_eq)^2
                # F = -dU/dx = - dU/dtheta * dtheta/dx = tau * dtheta/dx
                atomB.force += tau * grad_theta_B
                atomD.force += tau * grad_theta_D
                atomC.force += tau * grad_theta_C

    def get_internal_pe(self):
        atomB = self.atoms[0]
        atomC = self.atoms[1]
        atomD = self.atoms[2]
        
        rCB = atomB.pos - atomC.pos
        rCD = atomD.pos - atomC.pos
        dCB = np.linalg.norm(rCB)
        dCD = np.linalg.norm(rCD)
        
        pe_bond1 = 0.5 * self.k_bond * (dCB - self.req_b1)**2
        pe_bond2 = 0.5 * self.k_bond * (dCD - self.req_b2)**2
        
        cos_theta = np.dot(rCB, rCD) / (dCB * dCD)
        cos_theta = max(-1.0, min(1.0, cos_theta))
        theta = np.arccos(cos_theta)
        
        pe_angle = 0.5 * self.k_angle * (theta - self.theta_eq)**2
        
        return pe_bond1 + pe_bond2 + pe_angle

class State:
    def __init__(self, time, proj_pos, target_pos, pe_vib, ke_trans, ke_rot, ke_vib, tot_e):
        self.time = time
        self.pos_A = proj_pos
        self.pos_Target = target_pos # List of 3 positions
        self.pe_target_vib = pe_vib
        self.ke_target_trans = ke_trans
        self.ke_target_rot_inst = ke_rot
        self.ke_target_vib_inst = ke_vib
        self.total_energy = tot_e

class CollisionSystem3D:
    def __init__(self):
        # Default Params
        self.projectile = Particle(mass=1.0, radius=0.5, pos=[-15.0, 1.0, 0.5], vel=[10.0, 0.0, 0.0])
        
        # Triatomic (e.g. m=1, r=0.5, k_bond=100, k_angle=50)
        self.target = TriatomicTarget(m1=1.0, m2=1.0, m3=1.0, r1=0.5, r2=0.5, r3=0.5,
                                      k_bond=100.0, k_angle=50.0, req_b1=2.0, req_b2=2.0, theta_eq=np.radians(104.5))
                                      
        self.time = 0.0
        self.k_rep = 5000.0 # Stiff repulsion for hard-sphere like collisions
        self.damping = 0.0 # No damping to conserve energy
        
    def compute_all_forces(self):
        # 1. Internal target forces
        self.target.compute_internal_forces()
        
        # 2. Repulsive collision forces (Projectile vs Target Atoms)
        self.projectile.force.fill(0.0)
        
        for atom in self.target.atoms:
            r_vec = self.projectile.pos - atom.pos
            dist = np.linalg.norm(r_vec)
            overlap = (self.projectile.r + atom.r) - dist
            
            if overlap > 0:
                # Repulsive force
                f_mag = self.k_rep * overlap
                f_vec = f_mag * (r_vec / dist)
                
                self.projectile.force += f_vec
                atom.force -= f_vec

    def step_verlet(self, dt):
        """Velocity Verlet Integrator"""
        # 1. update positions and half-step velocities
        self.projectile.pos += self.projectile.vel * dt + 0.5 * (self.projectile.force / self.projectile.m) * dt**2
        self.projectile.vel += 0.5 * (self.projectile.force / self.projectile.m) * dt
        
        for atom in self.target.atoms:
            atom.pos += atom.vel * dt + 0.5 * (atom.force / atom.m) * dt**2
            atom.vel += 0.5 * (atom.force / atom.m) * dt
            
        # 2. recompute forces
        self.compute_all_forces()
        
        # 3. update full-step velocities
        self.projectile.vel += 0.5 * (self.projectile.force / self.projectile.m) * dt
        
        for atom in self.target.atoms:
            atom.vel += 0.5 * (atom.force / atom.m) * dt

        self.time += dt

    def get_state(self):
        # Calculate Energies
        kA = 0.5 * self.projectile.m * np.linalg.norm(self.projectile.vel)**2
        
        # Target Translation KE
        vcom = self.target.get_vel_com()
        ke_trans = 0.5 * self.target.total_mass * np.linalg.norm(vcom)**2
        
        # Target Rotational & Vibrational KE (Instantaneous approximations)
        # L = sum( r_i x p_i )
        com = self.target.get_com()
        L = np.zeros(3)
        I_tensor = np.zeros((3,3))
        
        ke_internal = 0.0
        for atom in self.target.atoms:
            r_rel = atom.pos - com
            v_rel = atom.vel - vcom
            L += np.cross(r_rel, atom.m * v_rel)
            ke_internal += 0.5 * atom.m * np.linalg.norm(v_rel)**2
            
            # Inertia tensor
            I_tensor += atom.m * (np.dot(r_rel, r_rel) * np.eye(3) - np.outer(r_rel, r_rel))
            
        # Optional: ke_rot = 0.5 * L^T * I^-1 * L
        # For a 3D molecule, this might be singular if linear, but usually 3D.
        ke_rot = 0.0
        try:
            I_inv = np.linalg.inv(I_tensor)
            ke_rot = 0.5 * np.dot(L, np.dot(I_inv, L))
        except np.linalg.LinAlgError:
            pass # Linear molecule issue, rotational energy is approximated 
            
        ke_vib = max(0.0, ke_internal - ke_rot)
        pe_vib = self.target.get_internal_pe()
        
        # Total Repulsive PE
        pe_rep = 0.0
        for atom in self.target.atoms:
            r_vec = self.projectile.pos - atom.pos
            dist = np.linalg.norm(r_vec)
            overlap = (self.projectile.r + atom.r) - dist
            if overlap > 0:
                pe_rep += 0.5 * self.k_rep * overlap**2
                
        tot_e = kA + ke_trans + ke_rot + ke_vib + pe_vib + pe_rep

        return State(
            time=self.time,
            proj_pos=self.projectile.pos.copy(),
            target_pos=[a.pos.copy() for a in self.target.atoms],
            pe_vib=pe_vib,
            ke_trans=ke_trans,
            ke_rot=ke_rot,
            ke_vib=ke_vib,
            tot_e=tot_e
        )
