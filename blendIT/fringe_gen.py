import numpy as np
import matplotlib.pyplot as plt
import tifffile as tiff
from pathlib import Path

# Parameters
rows, columns = 2000, 2000
x = np.arange(-(columns - 1) / 2, (columns - 1) / 2 + 1)
y = np.arange(-(rows - 1) / 2, (rows - 1) / 2 + 1)
X, Y = np.meshgrid(x, y)

c = 20.0
fc = c / (4.0 * columns)
maxFreqMultiplier = 20.0
phii = 0.0

# Fringe pattern
r = 75.0 + 75.0 * np.cos(2.0 * np.pi * maxFreqMultiplier * fc * X + phii)

# Normalize and convert to uint16
r_norm = (r - r.min()) / (r.max() - r.min())
r_uint16 = (r_norm * 65535).astype(np.uint16)

# Save as TIFF
output_path = Path("fringe_pattern.tiff")
tiff.imwrite(str(output_path), r_uint16)

# Display
plt.figure(figsize=(6, 6))
plt.imshow(r, cmap='gray', origin='lower')
plt.axis('off')
plt.title('Fringe Pattern')
plt.show()
