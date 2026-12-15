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

kili = mesh.Mesh.from_file('/home/miles/Mines/MATH550/project/kiliMesh.stl') # this is the simplified mesh after running topMeshExtractor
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
frameTimes = np.linspace(0, endTime, numFrames)  # take solution snapshots at these times for the animation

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

    # if we fail to solve, return an error as a sanity check
    if info != 0:
        raise RuntimeError("solver failed. fix your code bud")

    return Hnew.reshape(N, N)

# we use multiple dts for the sake of convergence analysis
# i found dt = 0.0125 to be close to the minimum for the solver to work
dtList = np.array([0.0125, 0.00625, 0.003125, 0.0015625, 0.00078125]) * secondsPerYear
runs = []

for dt in dtList:
    H = H0.copy()
    framesThisRun = np.zeros((numFrames, N, N))
    framesThisRun[0] = H.copy()
    nSteps = int(round((frameTimes[1] - frameTimes[0]) / dt))  # how many steps we need per snapshot given this dt
    for k in range(1, numFrames):  # runs once per frame to save one snapshot
        for m in range(nSteps):
            Hnew = implicitStep(H, dt)
            # numerical error sometimes gives us very small negative height. Remove it so it doesn't cause later problems.
            H = np.maximum(Hnew, 0.0)
        framesThisRun[k] = H.copy()

    print(f'finished iteration for dt = {dt / secondsPerYear} years')
    runs.append(framesThisRun)

# use smallest dt for animation below.
frames = runs[-1]
print("\nSolver done. Beginning plotting.")




### make convergence plot

# use smallest dt as 'reference solution'
referenceSol = runs[-1][-1]
errors = np.array([np.linalg.norm(referenceSol - run[-1])/np.linalg.norm(referenceSol) for run in runs[:-1]])
dtList = dtList[:-1] / secondsPerYear  # convert to years and avoid last time to avoid weirdness

# plot errors and a first order reference curve on loglog
firstOrderGuide = errors[0] * (dtList / dtList[0])
figConv, axConv = plt.subplots(figsize=(7, 5))
axConv.loglog(
    dtList, errors, "o-",
    label="Error w.r.t. finest $dt$"
)
axConv.loglog(
    dtList, firstOrderGuide, ":",
    label="First-order reference (slope = 1)"
)
axConv.set_xlabel(r"Timestep, $\Delta t$ (years)")
axConv.set_ylabel(r"$L^2$ error")
axConv.set_title("Temporal convergence of numerical glacier flow solution")
axConv.grid(True)
axConv.legend()
figConv.tight_layout()
figConv.savefig("convergencePlot.png")
print("saved convergence plot")




### make solution animation

heightScale = 1  # determines how tall u looks relative to topography
plottingCutoff = 1.0  # only plots u when it's above this value

# initialize figure
fig = plt.figure(figsize=(8, 6)) # dpi=80 optional argument
ax = fig.add_subplot(111, projection="3d")

# plot underlying topography
ax.plot_surface(
    X, Y, bedPlot,
    linewidth = 0,
    alpha = 0.65,
    cmap = 'terrain'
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
ax.invert_xaxis()  # put the most interesting behavior in front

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
        alpha=1.0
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
anim.save("glacierSolution.gif", fps=10)
print("animation saved.")
