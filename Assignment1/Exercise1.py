import numpy as np
import math

# (a)
M = np.array([[2,6,3],
              [17,2,17],
              [12,2,6],
              [17,4,14],
              [0,17,18]])

a = np.array([3,0,-5])
b = np.array([5,0,3])
c = np.array([7,13,7])

# (b)
bc = np.dot(b,c)
print("------------------------- (b) -------------------------------")
print(f"b dot c = {bc}")

# (c)
Mc = M * c
print("------------------------- (c) -------------------------------")
print(f"M * c = {Mc}")

# (d)
Mb = np.dot(M,b)
aTc = np.dot(a.T,c)
MbaTc = Mb * aTc
print("------------------------- (d) -------------------------------")
print(f"Mb : {Mb}\naTc : {aTc}\nMbaTc : {MbaTc}")

# (e) Find the magnitude of a,b and c
magnitude_a = np.sqrt(np.sum(a*a))
magnitude_b = np.sqrt(np.sum(b*b))
magnitude_c = np.sqrt(np.sum(c*c))
print("------------------------- (e) -------------------------------")
print(f"Magnitude A: {magnitude_a}\nMagnitude B: {magnitude_b}\nMagnitude C: {magnitude_c}")

# (f)
norm_a = a / magnitude_a
norm_b = b / magnitude_b
norm_c = c / magnitude_c
print("------------------------- (f) -------------------------------")
print(f"Normalized a : {norm_a}\nNormalized b : {norm_b}\nNormalized c : {norm_c}")

# (g)
theta = math.acos(np.dot(a,b) / (magnitude_a*magnitude_b)) * 180/math.pi
print("------------------------- (g) -------------------------------")
print(f"Angle between a and b: {theta}")

# (h)
d = np.cross(a,b)
print("------------------------- (h) -------------------------------")
print(f"Vector perpendicular to a and b : {d}")

# (i)
# Normalize and make a, b and d unit vectors
magnitude_d = np.sqrt(np.sum(d*d))
norm_d = d / magnitude_d
magnitude_norm_a = np.sqrt(np.sum(norm_a*norm_a))
magnitude_norm_b = np.sqrt(np.sum(norm_b*norm_b))
magnitude_norm_d = np.sqrt(np.sum(norm_d*norm_d))
print("------------------------- (i) -------------------------------")
print(f"Magnitude Norm a: {magnitude_norm_a}\nMagnitude Norm b: {magnitude_norm_b}\nMagnitude Norm d: {magnitude_norm_d}\n")
# Pairwise dot product must be 0
print(f"norm_a dot norm_b: {np.dot(norm_a,norm_b)}\nnorm_b dot norm_d: {np.dot(norm_b,norm_d)}\nnorm_a dot norm_d: {np.dot(norm_a,norm_d)}\n")

# Create an orthonormal matrix Q
Q = np.array([norm_a,norm_b,norm_d])
print(f"Q : {Q}\n")

# Check if orthonormal with:
# 1) Q*Q.T = Q.T*Q = I
# 2) Q.T = Q.Inv
# 3) det(Q) = 1 or -1 (rotation or reflection matrix)
assert(np.allclose(np.dot(Q.T,Q) , np.dot(Q.T,Q) , np.eye(3))), "Check 1 FAILED"
print("CHECK 1 SUCCESS: Q*Q.T = Q.T*Q = I")
assert(np.allclose(Q.T , np.linalg.inv(Q))), "Check 2 FAILED"
print("CHECK 2 SUCCESS: Q.T = Q.Inv")
assert(np.allclose(np.linalg.det(Q),1) or np.allclose(np.linalg.det(Q),-1)), "Check 3 FAILED"
print(f"CHECK 3 SUCCESS: det(Q) : {np.linalg.det(Q)}")