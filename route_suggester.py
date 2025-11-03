import requests

def get_alternate_route(lat1, lon1, lat2, lon2):
    try:
        url = f"https://router.project-osrm.org/route/v1/driving/{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson"
        res = requests.get(url).json()
        route = res["routes"][0]["geometry"]
        return route
    except Exception as e:
        print("Route error:", e)
        return None
