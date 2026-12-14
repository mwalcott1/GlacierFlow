import warnings

warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
)

import numpy as np
from stl import mesh
from matplotlib import pyplot as plt
import scipy.sparse as sp
from scipy.interpolate import LinearNDInterpolator
from matplotlib.animation import FuncAnimation
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg


### import stl mesh, make our finite difference grid, and interpolate the stl onto said grid (makes things run faster)

kili = mesh.Mesh.from_file('kiliMesh.stl') # this is the simplified mesh after running topMeshExtractor
faces = kili.vectors

# we're solving our problem on -5000 < x, y < 5000 meters
a = -5000
b = 5000
N = 101
dx = (b-a)/(N-1)
xspan = np.linspace(a,b,N) # these two used for plotting later
yspan = xspan.copy()


# interpolate the stl onto our grid
pts = faces.reshape(-1, 3)
pts*=100
_, idx = np.unique(np.round(pts[:, :2], 6), axis=0, return_index=True) # gets idx of unique vertices out of the stl triangles
X, Y = np.meshgrid(xspan, yspan)
bedPlot = LinearNDInterpolator(pts[idx, :2], pts[idx, 2], fill_value=np.nan)(X, Y)
bed = np.where(np.isfinite(bedPlot), bedPlot, 0.0)  # there are some nans, replace with 0
# bed now holds z values for every x, y in our grid

print("stl import and interpolation done. now beginning numerical solution")




### numerical solver

# define constants
n = 3
rho = 910
g = 9.81
A = 2.4e-24  # Pa^-3 s^-1
beta = 1.6e11  # Pa s m^-1

# M = (rho*g*H^2 / beta) + (2A(rho*g)^n / (n+2)) * H^{n+2} * |gradh(b + H)|^{n-1}
# dH/dt = gradh . ( M(H, |gradh(s)|) * gradh(b + H) )

# (H{k+1} - H{k})/dt = gradh . ( M(H{k}, |gradh(s)|) * gradh(b) +  M(H{k}, |gradh(s)|) * gradh(H{k+1}))
#                    = gradh . (M{k} * gradh(b))  +  gradh . (M{k} * gradh(H{k+1}))
#                    =                            +  L(M{k}) * H{k+1}

# (1 - dt*L(M{k})) * H{k+1} = H{k} + dt * (gradh . (M{k} * gradh(b)))

secondsPerYear = 365*24*60*60
endTime = 25.0*secondsPerYear
numFrames = 251
frameTimes = np.linspace(0, endTime, numFrames)  # using adaptive time-stepping, we'll get as close as we can to this

# initial ice profile
H0 = np.zeros((N, N), dtype=float)
H0[(X + 250.0)**2 + (Y + 500.0)**2 < (1000)**2] = 50.0  # circle


def M(H):
    # mass moves across the shared wall between cells
    s = H + bed  # height of top of glacier
    sx = np.gradient(s, dx, axis=1)
    sy = np.gradient(s, dx, axis=0)

    # normal slopes across wall between cells
    Sx = np.diff(s, axis=1)/dx
    Sy = np.diff(s, axis=0)/dx

    # transverse slope interpolated onto the wall
    Sy_x = 0.5 * (sy[:,:-1] + sy[:,1:])
    Sx_y = 0.5 * (sx[:-1,:] + sx[1:,:])

    gx = np.hypot(Sx, Sy_x) # flow in across x walls
    gy = np.hypot(Sy, Sx_y)

    # also interpolate ice height on x and y walls
    Hx = 0.5 * (np.maximum(H[:, :-1], 0.0) + np.maximum(H[:, 1:], 0.0))
    Hy = 0.5 * (np.maximum(H[:-1, :], 0.0) + np.maximum(H[1:, :], 0.0))

    Mx = rho*g*Hx**2 / beta + 2*A*(rho*g)**n / (n+2) * Hx**(n+2) * gx**(n-1)
    My = rho*g*Hy**2 / beta + 2*A*(rho*g)**n / (n+2) * Hy**(n+2) * gy**(n-1)

    return Mx, My


ids = np.arange(N * N).reshape(N, N)  # give each grid cell (i, j) an id (i*N+j)
p, q = ids[:, :-1].ravel(), ids[:, 1:].ravel()  # each horizontal neighbor pair: p is left of q
r, s = ids[:-1, :].ravel(), ids[1:, :].ravel()  # each vert neighbor pair
rows = np.concatenate((ids.ravel(), p, q, r, s))
cols = np.concatenate((ids.ravel(), q, p, s, r))


def implicitStep(H, dt):
    Mx, My = M(H)
    # kL, kR, kB, kT, bedL, bedR, bedB, bedT = boundaryOutflow(H)

    cx = dt * Mx / dx**2  # face conductances
    cy = dt * My / dx**2

    diag = np.ones_like(H)  # start with the identity (from above equations)
    diag[:, :-1] += cx  # add right conductance if not on right wall, etc
    diag[:, 1:]  += cx
    diag[:-1, :] += cy
    diag[1:, :]  += cy

    data = np.concatenate((diag.ravel(), -cx.ravel(), -cx.ravel(), -cy.ravel(), -cy.ravel()))  # matches rows, cols
    mat = coo_matrix((data, (rows, cols)), shape=(N * N, N * N)).tocsr()

    # interior bed-slope forcing + outer boundary bed contributions
    Fx = Mx * np.diff(bed, axis=1) / dx
    Fy = My * np.diff(bed, axis=0) / dx
    bedTerm = np.zeros_like(H)
    bedTerm[:, 1:]  -= Fx / dx
    bedTerm[:, :-1] += Fx / dx
    bedTerm[1:, :]  -= Fy / dx
    bedTerm[:-1, :] += Fy / dx

    rhs = H+ dt * bedTerm
    # do implicit solve!
    preconditioner = diags(1.0 / diag.ravel())
    Hnew, info = cg(mat, rhs.ravel(), x0=H.ravel(), M=preconditioner, rtol=1e-8, atol=1e-10, maxiter=2000)

    # if we fail to solve, return None to signal that we need smaller time step
    if info != 0:
        return None
    return Hnew.reshape(N, N)


# do the time stepping
frames = np.zeros((numFrames, N, N))  # store our snapshots in here
frames[0] = H0.copy()  # initial conditino
t = 0.0  # or not. doesn't really matter as long as you change endTime accordingly
dtNext = 0.02 * secondsPerYear
dtMax = 0.25 * secondsPerYear
H = H0
for k in range(1, numFrames):  # we already have a t = 0 snapshot
    snapshotTime = frameTimes[k]
    while t < snapshotTime - 1e-8:  # little bit of tolerance in case we happen to get riiight up next to it
        dtStep = min(dtNext, dtMax, snapshotTime - t)
        while True:
            Hnew = implicitStep(H, dtStep)
            if Hnew is not None:
                change = np.max(abs(Hnew - H))
                negFrac = max(0, -Hnew.min()) / max(1, H.max())
            else:
                change = np.inf
                negFrac = np.inf
            allowed = 0.05*max(1, H.max())
            if Hnew is not None and np.isfinite(Hnew).all() and negFrac <= 1e-3 and change <= allowed:
                break
            # otherwise we have weird stuff and we probably want smaller dt
            dtStep *= 0.5
            if dtStep < 1e-8 * secondsPerYear:
                raise RuntimeError("t got too small. check spatial scaling")
        H = np.maximum(Hnew, 0.0)
        t += dtStep
        # make dt bigger if we can
        if change < 0.5 * allowed:
            dtNext = min(1.5*dtStep, dtMax)
        else:
            dtNext = dtStep
    frames[k] = H.copy()
    # testing print, can remove later
    # print(f'Frame {k+1}/{numFrames}: t = {t / secondsPerYear:.2f} yr, max H = {H.max():.2f} m')

print("solver done. beginning plotting")




### actual plotting

heightScale = 1  # determines how tall u looks relative to topography
plottingCutoff = 1.0  # only plots u when it's above this value

# initialize figure
fig = plt.figure(figsize=(8, 6)) # dpi=80 optional argument
ax = fig.add_subplot(111, projection="3d")

# plot underlying topography
ax.plot_surface(
    X, Y, bedPlot,
    # color="#5c6773",
    linewidth = 0,
    # antialiased=False  # what does this do
    alpha = 0.65,
    cmap = 'terrain'
    # zorder = 1  # what does this do
)

# set plotting region and axis labels
maxZ = np.nanmax(bed) + heightScale * max(frame.max() for frame in frames)
ax.set_xlim(a, b)
ax.set_ylim(a, b)
ax.set_zlim(0, maxZ)
ax.set_box_aspect([b - a, b - a, maxZ])
# axis lables????
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_zlabel("z (m)")
ax.invert_xaxis()  # put the most interesting stuff in front

surface = [None]  # this will hold the u-overlay. it's a list so the update function can change it
def update(i):
    if surface[0] is not None:  # delete old surface, if we have one
        surface[0].remove()

    # make the u overlay as bed + u where u is sufficiently big, and leave it as nan where it's small (so we don't plot it)
    uPlot = np.where(frames[i] > plottingCutoff, bed + heightScale * frames[i], np.nan)
    surface[0] = ax.plot_surface(
        X, Y, uPlot,
        color="#ff6b00",
        linewidth=0,
        shade=False,
        alpha=1.0
        # zorder=2 # keep this on top of terrain where it's thin close to
    )
    ax.set_title(f't = {frameTimes[i] / secondsPerYear:.1f} years')
    return surface[0]

anim = FuncAnimation(
    fig,
    update,
    frames=len(frames),
    interval=100,
    blit=False,
    repeat=True,
    repeat_delay=1000,
)

plt.tight_layout()

plt.subplots_adjust(top=0.9)
plt.show()
anim.save("glacierSolution.gif", writer="pillow", fps=10)  # swap to writer="ffmpeg" + "heat_3d.mp4" if installed
print("animation saved.")
