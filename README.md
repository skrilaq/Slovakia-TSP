# Slovakia 141-City TSP

A Python project that finds a closed road route through all 141 cities in Slovakia. The route starts and ends in Bratislava.

The project represents cities as vertices in a directed weighted graph. Edge weights are shortest road distances calculated using OpenStreetMap data and OSRM.

Cities with more than 50,000 inhabitants are distributed evenly along the route, with 15 or 16 journeys between consecutive large cities.

## Requirements

- Python
- Docker
- Internet connection
- Python packages listed in `requirements.txt`

## Installation and usage

Open a terminal in the project folder and install the dependencies:

```bash
python -m pip install -r requirements.txt

python slovakia_tsp.py prepare
python slovakia_tsp.py serve

```
Open a second terminal in the project folder and calculate the route:
```bash
python slovakia_tsp.py solve --start Bratislava --seconds 120 --map
```
Verify the saved result:
```bash
python slovakia_tsp.py verify results/report.json --start Bratislava
```
