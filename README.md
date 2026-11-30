# Measuring lift height with a smartphone

CSC1026 Group Project, Group 125

We rode a lift between floors with a phone running Physics Toolbox. It recorded acceleration (about 100 times a second) and air pressure (about once a second). For each ride we work out the height in two ways and compare it with the true height (floors travelled x 3.2 m).

- Pressure: height = -(pressure change) / (rho x g)
- Acceleration: integrate the vertical acceleration twice

We use rho = 1.20 kg/m^3 and g = 9.81 m/s^2. We recorded 8 rides: 0 to 6 (3 times), 6 to 0 (2 times), 4 to 0, 6 to 3 and 6 to 4.

We also tried a blood pressure monitor as a second pressure sensor, but it showed almost no change

### Access to Trello board: 
https://trello.com/invite/b/6aef3694e1ec0c8c5f646f49/ATTI3e2c079b2482c04bf40a36dda09217e751BDBCF3/my-trello-board

## How to run

```
pip install numpy scipy matplotlib
python main.py
```
## Files

- `main.py` runs the two scripts below, one after the other
- `scipy_clean.py` reads the raw data, cleans it and saves it in `data_clean`
- `Graphs.py` reads `data_clean`, works out the heights and makes the graphs
- `data_first_run/` the raw recordings (8 trial files, plus summary files the code doesn't use)
- `data_clean/` the cleaned recordings
- `graph../` PNG files of the graphs

## What the scipy does

- Keeps only the vertical acceleration (az). A lift only moves up and down
- Smooths az with a low-pass Butterworth filter (5 Hz), run forwards and backwards so the timing doesn't shift.
- Adds a column `pressure_updated`
- 
Graphs.py does cut some rows when it loads a ride: the first 100 (the first pressure reading is out of date) and the last 20 (the phone being picked up).

## Results

- Pressure heights come out about 9 to 18 percent too low.
- Acceleration heights are within about 10 percent for most rides. One ride (6 to 0, trial 2) is left out because the final velocity doesn't come back to zero.

## Obstacles faced

- Pressure only updates about once a second.
- Integrating acceleration is very sensitive to offset, noise and tilt of the phone, so errors grow quickly.
- Only 8 rides from one lift and one phone.
