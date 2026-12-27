# Skyrmion Maze

## Goal
Drive the Princess Spin skyrmion through the maze to rescue the Nano Knight before getting caught by King Skyrmion.

## Controls
- **Move:** Use the arrow keys, `WASD`, or drag on the maze surface to drive the skyrmion.
- **Tuning:** Use the sliders to control the current drive (`J`) and out-of-plane magnetic field (`Bz`), and select a difficulty preset.
- **Restart:** Click **Restart** or press `Enter` (outside buttons/inputs).

## How It Works
Your GPU solves the Landau–Lifshitz–Gilbert (LLG) magnetization dynamics in real time via WebGPU with spin-orbit torque, skyrmion Hall drift, and anisotropy regions.

## Requirements
- A WebGPU-capable browser (such as up-to-date Chrome, Edge, or Safari) with hardware acceleration enabled.
- Served over `http://localhost` or `https://` if your browser restricts WebGPU on `file://`.

##DEV MODE
- Add ?dev to the end of the link
- This will let you control a lot more configuration of the html
- This will also allow you to save control settings, and export both game and mumax files, which can be compared.
