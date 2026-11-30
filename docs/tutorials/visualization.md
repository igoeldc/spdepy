# Visualizing SPDE Solutions

This tutorial demonstrates the visualization functions provided by `spdepy`. We use a simulation result obtained from the stochastic heat equation introduced in [Simulating the Stochastic Heat Equation](stochastic_heat.md).

## Reconstructing the Solution

The simulator stores the spectral coefficients of the finite-dimensional approximation.

$$
u_N(t,x)=\sum_{k=1}^{N}X_k(t)e_k(x).
$$

The solution can be reconstructed at user-specified spatial coordinates.

```python
spatial_points = np.linspace(domain.left, domain.right, NUM_X)

solution = result.reconstruct(spatial_points)
```

The reconstructed array has shape `(num_times, num_x)`, where `num_times` is the number of stored temporal points and `num_x` is the number of requested spatial coordinates.

The spatial evaluation grid is independent of the number of retained spectral modes.

## Heatmaps

A heatmap represents the complete spatiotemporal solution using color to indicate the solution value.

```python
spde.plot_heatmap(
    result=result,
    xs=spatial_points,
    cmap="viridis",
)

plt.show()
```

The horizontal axis represents space, while the vertical axis represents time.

## Spatial Snapshots

A spatial snapshot represents the solution at a fixed time $t_i$.

$$
x\mapsto u_N(t_i,x).
$$

```python
time_index = result.num_times // 2

spde.plot_snapshot(
    result=result,
    time_index=time_index,
    xs=spatial_points,
)

plt.show()
```

The temporal index refers to a stored simulation time, which can be accessed through `result.times[time_index]`.

The underlying numerical values can also be obtained without plotting.

```python
snapshot = result.snapshot(
    time_index=time_index,
    xs=spatial_points,
)
```

## Temporal Trajectories

A temporal trajectory represents the evolution of the solution at a fixed spatial location $x_0$.

$$
t\mapsto u_N(t,x_0).
$$

```python
location = domain.midpoint

spde.plot_trajectory(
    result=result,
    x=location,
)

plt.show()
```

The underlying numerical values can be accessed through the simulation result.

```python
trajectory = result.trajectory(x=location)
```

## Three-Dimensional Surfaces

A surface plot represents the solution value as a third spatial dimension.

```python
spde.plot_surface(
    result=result,
    xs=spatial_points,
    cmap="viridis",
)

plt.show()
```

Surface plots provide an alternative representation of the same information displayed by heatmaps.

## Combining Visualizations

All four visualization functions return Matplotlib axes and accept an optional `ax` argument. This allows users to incorporate SPDE visualizations into existing Matplotlib figures.

```python
fig, ax = plt.subplots()

spde.plot_heatmap(
    result=result,
    xs=spatial_points,
    ax=ax,
)

ax.set_title("Stochastic heat equation")

plt.show()
```

Three-dimensional surface plots require three-dimensional axes when an existing `ax` is supplied.

```python
fig = plt.figure()
ax = fig.add_subplot(projection="3d")

spde.plot_surface(
    result=result,
    xs=spatial_points,
    ax=ax,
)

plt.show()
```

![Different visualizations of the stochastic heat equation](../assets/visualization.png)

The dashed horizontal line in the heatmap identifies the time used for the spatial snapshot. The dashed vertical line identifies the spatial location used for the temporal trajectory.

All four visualizations represent the same simulated realization.

## Numerical Considerations

Increasing the number of spatial evaluation points produces a finer representation of the reconstructed solution, but does not increase the number of retained spectral modes.

Similarly, visualization does not introduce additional temporal simulation points. Snapshots and trajectories are evaluated using the stored spectral coefficients.

The visualization functions do not display, save, or close figures automatically. Figure management remains under the user's control through Matplotlib.

## Running the Example

The complete example is available in [`examples/04_visualization.py`](../../examples/04_visualization.py).

From the repository root, run:

```bash
uv run python examples/04_visualization.py
```
