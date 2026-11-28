# Perlin-Noise-with-torch-convs
Use torch to produce Perlin Noise, by filtering discrete peaks


## 1. Motivation

I wrote this short script because I had the impression that the dominant Perlin Noise approach lacks intuition, pedagogy and elegance. The first time I read the algorithm in its common description, it gave me the impression of a black magic recipe.  
In addition, some implementations rely on for-loops, which make execution too long, or on manipulating large plane meshes during several consecutive steps, which can consume RAM.

Here, I propose a framework that fits naturally into signal processing theory, by applying a convolutional filter on equally spaced dirac peaks. This approach shows that there's really nothing particularly complicated or original behind Perlin Noise (applying filters is what we do all the time in signal processing, and Dirac peaks are common objects in this field). In reality, the ingenuity of Perlin Noise may lie more in combining the simplest possible arrangement of diracs (a grid), compensating for this simplicity by summing different octaves. On the other hand, I think it's important to emphasize the triviality of single-octave generation, so that non-mathy developers understand what's at stake.

Finally, the approach I'm proposing can be generalized fairly well by allowing the gradient grid or kernel to be deformed, thus unifying Perlin noise with other types of procedural noise. 

Here I implement this filtering approach by using a **transposed convolution** (PyTorch). This also makes it possible to make gradient descents, for example, in order to make a particular choice for our gradients so that the resulting noise meets certain criteria. .  




## 2. Concepts and Notation


We consider a 2D lattice of points \((i,j)\).  



\[
\text{PerlinNoise}(x, y) 
= \sum_{(i,j) \in \text{neighbors}} 
\Bigl[\; \mathbf{g}_{i,j} \cdot (x - i,\; y - j)\Bigr]
\times w_{i,j}(x, y),
\]

where \(\mathbf{g}_{i,j}\) is the **gradient vector** at grid point \((i,j)\) and \(w_{i,j}(x, y)\) is a *smoothstep/fade* weight.



- Each point \((i,j)\) has an associated **gradient** \(\mathbf{g}_{i,j} = (g_{i,j}^x,\; g_{i,j}^y)\).  
- In our PyTorch implementation, these gradients are stored in a 4D tensor \([1,\;2,\;H,\;W]\), where `H×W` is the size of the grid, and `2` is for \((x,y)\) components.

### 2.2 Offsets \(\Delta x\) and \(\Delta y\)

- For a pixel \((x,y)\) in a cell, we define
\[
\Delta x = x - i, 
\quad
\Delta y = y - j.
\]
- Our **kernel** will embed these offsets centered at \((i,j)\).  
  - The center of the kernel (index \(\approx \text{cell\_size}\)) corresponds to \(\Delta x=0\) and \(\Delta y=0\).

### 2.3 Fade (smoothstep) function

To weight contributions around \(\Delta x\) and \(\Delta y\), we use:

\[
\text{fade}(t) 
= 3\,t^2 \;-\; 2\,t^3,
\quad
t \in [0,1].
\]

- In a “centered” version, we ensure the fade is zero at \(\Delta x = \pm \text{cell\_size}\) and maximal at \(\Delta x=0\).

### 2.4 Building the transposed convolution kernel

1. **Offset field \(\Delta x,\Delta y\)**  
   Construct a 2D array of shape \((2\,\text{cell\_size}+1)\times(2\,\text{cell\_size}+1)\), where
   \[
     \Delta x \in [-\text{cell\_size},\,\text{cell\_size}],
     \quad
     \Delta y \in [-\text{cell\_size},\,\text{cell\_size}].
   \]

2. **Smoothstep/fade map**  
   Compute a 2D scalar map:
\[
t_x = 1 - \frac{|\Delta x|}{\text{cell\_size}}, 
\quad
t_y = 1 - \frac{|\Delta y|}{\text{cell\_size}},
\quad
\text{fade}(t_x) \times \text{fade}(t_y).
\]
   This yields 1 at the center and 0 at the edges.

3. **Final product \((\Delta x\cdot \text{fade}, \,\Delta y\cdot \text{fade})\)**  
   - A transposed convolution computes \(\mathbf{g}_{i,j}\cdot(\Delta x,\Delta y)\).  
   - We place two **kernel channels**:  
     \[
       K_{0}(\Delta x,\Delta y) = \Delta x \times \text{fade}, 
       \quad
       K_{1}(\Delta x,\Delta y) = \Delta y \times \text{fade}.
     \]
   - Multiplying \(g_{i,j}^x\) by \(K_{0}\) and \(g_{i,j}^y\) by \(K_{1}\), and summing, yields the desired dot product \((g_{i,j}^x\,\Delta x + g_{i,j}^y\,\Delta y)\times \text{fade}\).

### 2.5 Transposed Convolution Parameters

- **`in_channels = 2`**: because we have two gradient components \((g_{i,j}^x,\; g_{i,j}^y)\).  
- **`out_channels = 1`**: we want a single output channel (the noise).  
- **`kernel_size = 2*cell_size + 1`**: the spatial size of the kernel.  
- **`stride = cell_size`**: to “spread” each lattice point across the corresponding cell.  
- **`padding = cell_size`**: so that the kernel is centered on each input point.

## 3. Step-by-Step Procedure

1. **Build** a gradient grid \(\{\mathbf{g}_{i,j}\}\). For example, a \([1,\,2,\,4,\,4]\) tensor for a 4×4 lattice.  
2. **Build** the offset field \((\Delta x,\Delta y)\) of shape \((2\,\text{cell\_size}+1)\times(2\,\text{cell\_size}+1)\).  
3. **Compute** the centered fade map.  
4. **Combine** offset and fade into the kernel:
\[
\text{kernel}[\,0,\,0\,] = \Delta x \times \text{fade}, 
\quad
\text{kernel}[\,1,\,0\,] = \Delta y \times \text{fade}.
\]
   In PyTorch `ConvTranspose2d`, the weight shape is \([\text{in\_channels},\,\text{out\_channels},\,kH,\,kW]\).  
5. **Initialize** `nn.ConvTranspose2d(in_channels=2, out_channels=1, kernel_size=..., stride=..., padding=..., bias=False)` and copy the kernel into `convT.weight`.  
6. **Apply** the transposed conv on the gradient grid. The resulting 2D image is the **Perlin-like noise**.

## 4. Running the implementation

See the [working example](README.md#try-it) for the convolution and its four-corner equivalent.
