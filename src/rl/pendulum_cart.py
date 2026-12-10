import math, torch


# cart is at position y in [-1, 1], with pendulum at angle theta (measured from the vertical)
# goal is to balance the pendulum as long as possible while keeping the cart as centered as possible

# n is the number of parallel environments to run, going to be 1 realistically (lazy)

# state is (y, y', θ, θ')

MAX_OMEGA= torch.pi / 4
MAX_V= 2
L= 1.0
M= 1.0
G= 9.81
TRACK_SIZE=2

class PendulumCartAccel:
    def __init__(self, n, dt=0.05, substeps=5, max_steps=200, accel=9, kill_threshold=torch.pi/4, device='cpu'):
        self.n= n
        self.dev= device
        self.substeps= substeps
        self.dt= dt
        self.h= dt / substeps
        self.substeps= substeps
        self.max_steps= max_steps
        # I'm giving the nextwork direct control over the acceleration of the cart
        self.accelerations= torch.tensor([-accel, 0.0, accel], device=device)
        self.kill_threshold= kill_threshold

        # this holds our current state
        self.x= self._sample_init()
        self.t= torch.zeros(n, dtype=torch.long, device=device)
        # track dead instances
        self.killed= torch.zeros(n, dtype=torch.long, device=device)

    def _sample_init(self):
        '''
        Sample some initial position
        '''
        y= (2 * torch.rand(self.n, device=self.dev) - 1) * TRACK_SIZE
        y_prime= (2 * torch.rand(self.n, device=self.dev) - 1) * MAX_V
        theta= (2 * torch.rand(self.n, device=self.dev) - 1)  * self.kill_threshold
        theta_prime= (2 * torch.rand(self.n, device=self.dev) - 1) * MAX_OMEGA
        return torch.stack([y, y_prime, theta, theta_prime], dim=1)

    def f(self, x, u):
        '''
        Pendulum cart dynamics.
        input u directly controls the acceleration of the cart (by magic).
        '''
        y, yp, t, tp= x[..., 0], x[..., 1], x[..., 2], x[..., 3]
        # check if we're trying to go through a wall
        blocked= ((y >= TRACK_SIZE) & (u > 0)) | ((y <= -TRACK_SIZE) & (u < 0))
        # zero the acceleration in these cases
        a= torch.where(blocked, torch.zeros_like(u), u)
        ypp= a
        tpp= -a / L * torch.cos(t) + G / L * torch.sin(t)
        return torch.stack([yp, ypp, tp, tpp], dim=-1)

    def rk4(self, x, u):
        '''
        RK4 step
        '''
        h = self.h
        k1 = self.f(x, u)
        k2 = self.f(x + 0.5 * h * k1, u)
        k3 = self.f(x + 0.5 * h * k2, u)
        k4 = self.f(x + h * k3, u)
        return x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    def reward(self, x):
        '''
        I'm just going to have the reward decay to zero at the edges, to make the
        agent center the cart
        '''
        y= x[...,0]
        # return 1 - (y/TRACK_SIZE)**2
        # it wasn't going to the middle enough
        return torch.exp(-(y * 2/TRACK_SIZE)**2)

    def obs(self):
        '''
        Returns an observation. In this case it's just the state, though in the 
        future we could have sin(theta), cos(theta) instead of theta if the angle
        might go near the discontinuity
        '''
        return self.x

    def reset(self):
        '''
        Reset the environment
        '''
        self.x= self._sample_init()
        self.t.zero_()
        return self.obs()

    @torch.no_grad()
    def step(self, a):
        '''
        Take a step, given action a in [0, 1, 2] 
        (correspodning to accelerations [-accel, 0, accel])
        '''
        u, x= self.accelerations[a], self.x
        for _ in range(self.substeps):
            x= self.rk4(x, u)
            # if we hit a wall, stop
            oob= torch.abs(x[..., 0]) > TRACK_SIZE
            x[oob, 0]= x[oob, 0].clamp(-TRACK_SIZE, TRACK_SIZE)
            # the pendulum mass keeps the same angular velocity 
            # (but radial velocity of course goes to zero)
            # dθ_2 = dθ_1 + dy cos(θ) / l
            x[oob, 3]= x[oob,3] + x[oob, 1] * torch.cos(x[oob, 2]) / L
            # now we can reset the velocity
            x[oob, 1]= 0
        self.t += 1

        reward= self.reward(x)
        terminated= torch.abs(x[..., 2]) > self.kill_threshold
        truncated= self.t >= self.max_steps
        next_obs= x

        # automatically reset any instances which finished
        done= terminated | truncated
        self.x= torch.where(done[..., None], self._sample_init(), x)
        self.t= torch.where(done, torch.zeros_like(self.t), self.t)
        return next_obs, reward, terminated, truncated, self.obs()


class SingleEnv:
    def __init__(self, vec_env):
        assert vec_env.n == 1
        self.env= vec_env

    def reset(self):
        return self.env.reset()[0], {}

    def step(self, action):
        a= torch.tensor([action], device=self.env.dev)
        next_obs, r, term, trunc, _= self.env.step(a)
        return next_obs[0], float(r[0]), bool(term[0]), bool(trunc[0]), {}

    def obs(self):
        return self.env.obs()