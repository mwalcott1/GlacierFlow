import numpy as np
from stl import mesh
# the following two imports only used for plotting
from mpl_toolkits import mplot3d
from matplotlib import pyplot
import trimesh # type: ignore

kiliRaw = mesh.Mesh.from_file('kilimanjaroNoBase.stl')

# get faces, vertices, and normal vectors out of the stl data
facesRaw = kiliRaw.vectors
verticesRaw = np.around(np.unique(facesRaw.reshape([int(facesRaw.size/3), 3]), axis=0),2)
normals = kiliRaw.normals

# exclude bad faces (vertical/horizontal normals on the boundary) and associated vertices
tol = 1e-5
badFacesCount = 0
for i in range(len(facesRaw)):
    if abs(normals[i][0]) < tol or abs(normals[i][1]) < tol or abs(normals[i][2]) < tol: #if has horz/vert normal
        if any(abs(facesRaw[i][:,0]-50)<tol) or any(abs(facesRaw[i][:,1]-50)<tol) or any(abs(facesRaw[i][:,2])<tol): #if on boundary
            badFacesCount += 1

faces = np.zeros((len(facesRaw) - badFacesCount, 3, 3))
addedFacesCount = 0
for i in range(len(facesRaw)):
    if abs(normals[i][0]) < tol or abs(normals[i][1]) < tol or abs(normals[i][2]) < tol: #if has horz/vert normal
        if any(abs(facesRaw[i][:,0]-50)<tol) or any(abs(facesRaw[i][:,1]-50)<tol) or any(abs(facesRaw[i][:,2])<tol): #if on boundary
            continue
    # if not a bad face, it's a good face
    faces[addedFacesCount] = facesRaw[i]
    addedFacesCount += 1

# assemble good geometry back into an stl
kili = mesh.Mesh(np.zeros(faces.shape[0], dtype=mesh.Mesh.dtype))
kili.vectors = faces

kili.save('kiliMesh.stl')


# i originally simplified the stl but later decided I didn't want to
'''
print("removed unnecessary faces. now decimating")

kili = trimesh.load('kiliMesh.stl')
target_faces = 6000  # can monkey with this
kili = kili.simplify_quadric_decimation(face_count=target_faces)
kili.export('kiliMesh.stl')

print("decimation complete. happy meshing!")'''

# this plots the mesh if one is interested in doing so
'''
kili = mesh.Mesh.from_file('kiliMesh.stl')
figure = pyplot.figure(figsize=(8,6))
axes = figure.add_subplot(projection='3d')
axes.add_collection3d(mplot3d.art3d.Poly3DCollection(kili.vectors))
# scale = kili.points.flatten()
pyplot.show()'''
