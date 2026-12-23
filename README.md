# Relationship Explorer

A standalone Streamlit demo and reusable module for exploring selector relationships from a DataFrame. The sample CSV loads automatically and can be replaced through the file uploader.

## Run the demo

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Enter your nearest-location API URL in the sidebar to enable location lookups. The demo assumes a GET request with `lat` and `lon` query parameters. You may also configure `NEAREST_LOCATION_URL` as an environment variable.

## Integrate with an existing Streamlit app

Copy `relationship_explorer.py` into your app and pass your existing DataFrame directly to the explorer.

```python
from functools import partial
from relationship_explorer import render_relationship_explorer, request_nearest_location

lookup = partial(request_nearest_location, endpoint="https://your-api/nearest")

visible_df = render_relationship_explorer(
    relationship_df,
    nearest_location_lookup=lookup,
    key="selector_network",
)
```

You can pass any callable that accepts `latitude, longitude` and returns the location result. For example, use your existing API client for authentication or a different HTTP method. Omit the callback to disable the lookup. `visible_df` contains the rows remaining after hiding selectors and applying the method filter.

Input columns are `TO`, `FROM`, `Method`, `first seen`, `last seen`, and `times seen`. Selector IDs can include a type suffix such as `<IMEI>` or `<geoHash>`.

## How the graph works

- Each selector or geohash is a node. Click a node or choose the selector from the dropdown to inspect its observations and relationships.
- Non-location selectors use a spacious force-directed layout. Geohash nodes sit on a dedicated row below them, ordered by the average horizontal position of their connected selectors to reduce crossing lines.
- Blue edges indicate outgoing `FROM → TO` relationships, red indicates incoming, and purple indicates observations in both directions. The selected node is the reference for its connections. Beyond the selected node, the endpoint nearest it is the direction reference. Arrowheads show the actual direction.
- Thicker edges represent more total observations between a pair of selectors, and larger nodes represent more observations across their connected relationships. Sizes use a logarithmic scale relative to the largest currently visible count. Hover over an edge to see its total and per-direction counts, or enable edge count labels.
- Hide a node through the detail panel or the hidden-selector control. Remove it from that control to restore its relationships. Hidden selections are retained in the current Streamlit session.
- Geohashes are decoded to bounding polygons and their center coordinates. The location panel can show either the selected node's geohashes or all visible geohashes, export GeoJSON, and send a chosen center to the nearest-location API.

## Reusable functions

| Function | Purpose |
|---|---|
| `prepare_relationships(data)` | Validate and normalize the input DataFrame |
| `filter_relationships(rows, hidden, methods)` | Apply hidden-selector and method filters |
| `build_graph(rows)` | Build the directed NetworkX graph |
| `graph_figure(graph, focus)` | Build the interactive Plotly graph |
| `decode_geohash(value)` | Get a cell's center, bounds, and GeoJSON polygon |
| `location_geojson(cells)` | Build a GeoJSON feature collection |
| `request_nearest_location(lat, lon, endpoint=...)` | Call the nearest-location API |
| `render_relationship_explorer(data, ...)` | Render the complete interactive Streamlit component |
