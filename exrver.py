
import OpenEXR
import Imath
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def load_exr(path):
    """Load EXR and return (H, W, C) array."""
    exr_file = OpenEXR.InputFile(path)
    header = exr_file.header()

    dw = header['dataWindow']
    width  = dw.max.x - dw.min.x + 1
    height = dw.max.y - dw.min.y + 1

    channels = list(header['channels'].keys())
    print("Channels:", channels)

    FLOAT = Imath.PixelType(Imath.PixelType.FLOAT)

    data = []
    for c in channels:
        raw = exr_file.channel(c, FLOAT)
        arr = np.frombuffer(raw, dtype=np.float32).reshape(height, width)
        data.append(arr)

    img = np.stack(data, axis=-1)
    return img


# ===============================
# Paste your EXR path here
# ===============================
path = "/tmp/blender_exr_output/capture_data_rotX_0_fringe.exr"   # <-- EDIT THIS LINE
# ===============================

img = load_exr(path)

# If RGB, convert to grayscale for 3D plotting
if img.shape[-1] >= 3:
    Z = img[..., 0]  # Take Red channel (you can choose G or B also)
else:
    Z = img[..., 0]

H, W = Z.shape

# Create X, Y grid
X, Y = np.meshgrid(np.arange(W), np.arange(H))

# 3D plot
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

ax.plot_surface(X, Y, Z, linewidth=0, antialiased=False)

ax.set_title("3D Surface Plot of EXR", fontsize=15)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Intensity")

plt.show()
