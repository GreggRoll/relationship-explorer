"""Reusable Streamlit network and location explorer for relationship DataFrames."""

from dataclasses import dataclass
from html import escape
import json
import math
from typing import Callable, Any

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st


COLUMNS = ["TO", "FROM", "Method", "first seen", "last seen", "times seen"]
GEOHASH_ALPHABET = "0123456789bcdefghjkmnpqrstuvwxyz"
DIRECTION_COLORS = {"Outgoing": "#2563eb", "Incoming": "#dc2626", "Both ways": "#9333ea"}


@dataclass(frozen=True)
class GeohashCell:
    geohash: str
    south: float
    west: float
    north: float
    east: float

    @property
    def latitude(self) -> float:
        return (self.south + self.north) / 2

    @property
    def longitude(self) -> float:
        return (self.west + self.east) / 2

    @property
    def polygon(self) -> dict:
        """GeoJSON polygon with coordinates in longitude/latitude order."""
        return {"type": "Polygon", "coordinates": [[
            [self.west, self.south], [self.east, self.south],
            [self.east, self.north], [self.west, self.north],
            [self.west, self.south],
        ]]}


def selector_parts(selector: str) -> tuple[str, str]:
    identifier, separator, kind = selector.rpartition("<")
    if separator and kind.endswith(">"):
        return identifier, kind[:-1]
    return selector, "Selector"


def is_geohash(selector: str) -> bool:
    return selector_parts(selector)[1].casefold() == "geohash"


def display_name(selector: str) -> str:
    identifier, kind = selector_parts(selector)
    return f"{identifier} ({kind})"


def decode_geohash(value: str) -> GeohashCell:
    """Decode either a raw geohash or a geohash<geoHash> selector."""
    code = selector_parts(value.strip())[0].lower()
    if not code or any(c not in GEOHASH_ALPHABET for c in code):
        raise ValueError(f"Invalid geohash: {value}")

    latitude = [-90.0, 90.0]
    longitude = [-180.0, 180.0]
    longitude_bit = True
    for character in code:
        number = GEOHASH_ALPHABET.index(character)
        for mask in (16, 8, 4, 2, 1):
            bounds = longitude if longitude_bit else latitude
            midpoint = sum(bounds) / 2
            bounds[0 if number & mask else 1] = midpoint
            longitude_bit = not longitude_bit

    return GeohashCell(code, latitude[0], longitude[0], latitude[1], longitude[1])


def prepare_relationships(data: pd.DataFrame) -> pd.DataFrame:
    """Validate the expected input schema and preserve the caller's DataFrame."""
    missing = set(COLUMNS) - set(data.columns)
    if missing:
        raise ValueError(f"Missing columns: {', '.join(sorted(missing))}")
    rows = data[COLUMNS].copy()
    for column in ("TO", "FROM", "Method"):
        rows[column] = rows[column].astype("string").str.strip()
        if column != "Method":
            rows[column] = rows[column].str.replace(r"\<", "<", regex=False)
        if rows[column].isna().any() or rows[column].eq("").any():
            raise ValueError(f"{column} contains an empty value.")
    for column in ("first seen", "last seen"):
        rows[column] = pd.to_datetime(rows[column], format="mixed", errors="coerce")
        if rows[column].isna().any():
            raise ValueError(f"{column} contains an invalid date.")
    if (rows["first seen"] > rows["last seen"]).any():
        raise ValueError("First seen must be on or before last seen.")

    counts = pd.to_numeric(rows["times seen"], errors="coerce")
    if counts.isna().any() or (counts <= 0).any() or (counts % 1 != 0).any():
        raise ValueError("Times seen must contain positive whole numbers.")
    rows["times seen"] = counts.astype("int64")
    return rows


def all_selectors(rows: pd.DataFrame) -> list[str]:
    return sorted(set(rows["TO"]) | set(rows["FROM"]))


def filter_relationships(rows: pd.DataFrame, hidden: list[str], methods: list[str]) -> pd.DataFrame:
    return rows.loc[
        ~rows["TO"].isin(hidden) & ~rows["FROM"].isin(hidden) & rows["Method"].isin(methods)
    ]


def build_graph(rows: pd.DataFrame) -> nx.DiGraph:
    """Aggregate observations in each FROM -> TO direction, across selected methods."""
    graph = nx.DiGraph()
    for (source, target), group in rows.groupby(["FROM", "TO"], sort=True):
        graph.add_edge(source, target, times_seen=int(group["times seen"].sum()),
                       methods=", ".join(sorted(group["Method"].unique())))
    return graph


def relationship_edges(graph: nx.DiGraph, focus: str) -> list[dict]:
    """Return one edge per pair, with direction relative to the focus.

    For other pairs, the endpoint nearer the focus is the reference; ties are
    ordered by selector ID. Arrowheads always indicate the actual direction.
    """
    pairs = {tuple(sorted((source, target))) for source, target in graph.edges()}
    distances = nx.single_source_shortest_path_length(graph.to_undirected(), focus) if focus in graph else {}
    result = []
    for first, second in sorted(pairs):
        reference, other = sorted((first, second), key=lambda node: (distances.get(node, math.inf), node))
        forward = graph.get_edge_data(reference, other)
        reverse = graph.get_edge_data(other, reference) if reference != other else None
        direction = "Both ways" if forward and reverse else "Outgoing" if forward else "Incoming"
        times_seen = sum(data["times_seen"] for data in (forward, reverse) if data)
        result.append({"reference": reference, "other": other, "forward": forward,
                       "reverse": reverse, "direction": direction, "times_seen": times_seen})
    return result


def observation_size(count: int, largest: int, minimum: float, maximum: float) -> float:
    """Scale visible observation counts logarithmically into display sizes."""
    if largest <= 1:
        return minimum
    return minimum + (maximum - minimum) * math.log(max(1, count)) / math.log(largest)


def network_positions(graph: nx.Graph) -> dict[str, tuple[float, float]]:
    """Keep selector relationships in the main layout and geohashes in a bottom row."""
    selectors = [node for node in graph if not is_geohash(node)]
    selector_graph = graph.subgraph(selectors)
    # Lay out the selectors independently so geohashes cannot crowd them together.
    positions = {node: (float(x) * 1.35, float(y)) for node, (x, y) in
                 nx.spring_layout(selector_graph, seed=42, weight=None, scale=1.6,
                                  k=1.8 / math.sqrt(max(1, len(selectors))), iterations=150).items()}
    locations = [node for node in graph if is_geohash(node)]
    if not locations:
        return positions

    def location_order(node: str) -> tuple[float, str]:
        connected_x = [positions[neighbor][0] for neighbor in graph.neighbors(node) if not is_geohash(neighbor)]
        average = sum(connected_x) / len(connected_x) if connected_x else 0.0
        return average, node

    locations.sort(key=location_order)
    selector_x = [positions[node][0] for node in selectors]
    selector_y = [positions[node][1] for node in selectors]
    left, right = min(selector_x, default=-1.0), max(selector_x, default=1.0)
    center = (left + right) / 2
    row_y = min(selector_y, default=0.65) - 0.65
    span = max(right - left, 0.40 * (len(locations) - 1))
    for index, node in enumerate(locations):
        x = center if len(locations) == 1 else center - span / 2 + span * index / (len(locations) - 1)
        positions[node] = (x, row_y)
    return positions


def graph_figure(graph: nx.DiGraph, focus: str, *, show_counts: bool = False) -> go.Figure:
    undirected = graph.to_undirected()
    positions = network_positions(undirected)
    figure = go.Figure()
    edges = relationship_edges(graph, focus)
    largest_edge = max((edge["times_seen"] for edge in edges), default=1)
    node_counts = dict.fromkeys(graph.nodes, 0)
    for source, target, data in graph.edges(data=True):
        node_counts[source] += data["times_seen"]
        if source != target:
            node_counts[target] += data["times_seen"]
    largest_node = max(node_counts.values(), default=1)
    edge_points = {}
    label_points = {"x": [], "y": [], "text": []}

    for edge in edges:
        reference, other = edge["reference"], edge["other"]
        x0, y0 = positions[reference]
        x1, y1 = positions[other]
        color = DIRECTION_COLORS[edge["direction"]]
        count = edge["times_seen"]
        # Group similar line widths to keep the number of Plotly traces bounded.
        width = round(observation_size(count, largest_edge, 1.5, 8.5) * 2) / 2
        arrow_width = min(3.5, max(1.5, width / 2))
        hover = [f"<b>{count:,} total observations</b>"]
        for source, target, data in ((reference, other, edge["forward"]),
                                     (other, reference, edge["reverse"])):
            if data:
                hover.append(f"{escape(display_name(source))} → {escape(display_name(target))}"
                             f"<br>{escape(data['methods'])} · {data['times_seen']:,} observations")

        if reference == other:
            angles = [index * math.tau / 24 for index in range(25)]
            x_values = [x0 + 0.08 * (1 + math.cos(angle)) for angle in angles]
            y_values = [y0 + 0.08 * math.sin(angle) for angle in angles]
            figure.add_annotation(x=x_values[8], y=y_values[8], ax=x_values[6], ay=y_values[6],
                                  xref="x", yref="y", axref="x", ayref="y", text="", showarrow=True,
                                  arrowhead=3, arrowwidth=arrow_width, arrowcolor=color)
        else:
            x_values, y_values = [x0, (x0 + x1) / 2, x1], [y0, (y0 + y1) / 2, y1]
            for start, end, present in ((0.56, 0.78, edge["forward"]), (0.44, 0.22, edge["reverse"])):
                if present:
                    figure.add_annotation(x=x0 + (x1 - x0) * end, y=y0 + (y1 - y0) * end,
                                          ax=x0 + (x1 - x0) * start, ay=y0 + (y1 - y0) * start,
                                          xref="x", yref="y", axref="x", ayref="y", text="", showarrow=True,
                                          arrowhead=3, arrowwidth=arrow_width, arrowcolor=color)

        group = edge_points.setdefault((edge["direction"], width), {"x": [], "y": [], "text": []})
        group["x"].extend([*x_values, None])
        group["y"].extend([*y_values, None])
        group["text"].extend(["<br><br>".join(hover)] * len(x_values) + [None])
        if show_counts:
            index = 0 if reference == other else 1
            label_points["x"].append(x_values[index])
            label_points["y"].append(y_values[index])
            label_points["text"].append(f"{count:,}")

    for direction, color in DIRECTION_COLORS.items():
        groups = [(width, group) for (kind, width), group in edge_points.items() if kind == direction]
        for index, (width, group) in enumerate(sorted(groups)):
            figure.add_trace(go.Scatter(x=group["x"], y=group["y"], mode="lines",
                                       line=dict(color=color, width=width), name=direction,
                                       legendgroup=direction, showlegend=index == 0,
                                       text=group["text"], hovertemplate="%{text}<extra></extra>"))

    if show_counts:
        figure.add_trace(go.Scatter(x=label_points["x"], y=label_points["y"], mode="text",
                                   text=label_points["text"], textposition="top center",
                                   textfont=dict(size=11), hoverinfo="skip", showlegend=False))

    for kind, nodes, color, symbol in (
        ("Selector", [node for node in graph if not is_geohash(node)], "#475569", "circle"),
        ("Geohash", [node for node in graph if is_geohash(node)], "#0d9488", "diamond"),
    ):
        if not nodes:
            continue
        labels = [selector_parts(node)[0] for node in nodes]
        figure.add_trace(go.Scatter(
            x=[positions[node][0] for node in nodes], y=[positions[node][1] for node in nodes],
            mode="markers+text" if len(graph) <= 60 else "markers", name=kind,
            text=[label if len(label) <= 12 else f"{label[:5]}…{label[-5:]}" for label in labels],
            textposition="bottom center", textfont=dict(size=12),
            customdata=[[node] for node in nodes],
            hovertext=[f"{escape(display_name(node))}<br>{undirected.degree(node)} connections"
                       f"<br>{node_counts[node]:,} observations" for node in nodes],
            hovertemplate="%{hovertext}<extra></extra>",
            marker=dict(color=["#f59e0b" if node == focus else color for node in nodes], symbol=symbol,
                        size=[observation_size(node_counts[node], largest_node, 13, 36) for node in nodes],
                        line=dict(color="white", width=[3 if node == focus else 1.5 for node in nodes])),
            unselected=dict(marker=dict(opacity=1)),
        ))

    figure.update_layout(height=780, margin=dict(l=18, r=18, t=16, b=20), clickmode="event+select",
                         dragmode="pan", hovermode="closest", showlegend=True,
                         legend=dict(orientation="h", yanchor="bottom", y=1, x=0),
                         xaxis=dict(visible=False, fixedrange=False, showgrid=False),
                         yaxis=dict(visible=False, fixedrange=False, showgrid=False, scaleanchor="x"))
    return figure


def selector_relationships(rows: pd.DataFrame, selector: str) -> pd.DataFrame:
    return rows.loc[(rows["TO"] == selector) | (rows["FROM"] == selector)].copy()


def selector_locations(rows: pd.DataFrame, selector: str | None = None) -> tuple[list[tuple[str, GeohashCell]], list[str]]:
    """Decode locations associated with a selector, or all locations in the rows."""
    related = selector_relationships(rows, selector) if selector is not None else rows
    locations = [node for node in all_selectors(related) if is_geohash(node)]
    if selector is not None and is_geohash(selector):
        locations = [selector]
    cells, invalid = [], []
    for node in locations:
        try:
            cells.append((node, decode_geohash(node)))
        except ValueError:
            invalid.append(node)
    return cells, invalid


def location_geojson(cells: list[tuple[str, GeohashCell]]) -> dict:
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "id": node, "geometry": cell.polygon,
         "properties": {"selector": node, "geohash": cell.geohash,
                        "latitude": cell.latitude, "longitude": cell.longitude}}
        for node, cell in cells
    ]}


def location_figure(cells: list[tuple[str, GeohashCell]], map_style: str = "open-street-map") -> go.Figure:
    figure = go.Figure()
    for _, cell in cells:
        boundary = cell.polygon["coordinates"][0]
        figure.add_trace(go.Scattermap(
            lon=[point[0] for point in boundary], lat=[point[1] for point in boundary],
            mode="lines", fill="toself", fillcolor="rgba(13,148,136,0.28)",
            line=dict(color="#0d9488", width=2), hoverinfo="skip", showlegend=False,
        ))
    figure.add_trace(go.Scattermap(
        lon=[cell.longitude for _, cell in cells], lat=[cell.latitude for _, cell in cells],
        mode="markers", marker=dict(size=10, color="#0f766e"),
        text=[cell.geohash for _, cell in cells],
        hovertemplate="%{text}<br>Lat: %{lat:.6f}<br>Lon: %{lon:.6f}<extra></extra>",
        showlegend=False,
    ))
    south = min(cell.south for _, cell in cells)
    north = max(cell.north for _, cell in cells)
    west = min(cell.west for _, cell in cells)
    east = max(cell.east for _, cell in cells)
    span = max(north - south, east - west, 1e-8)
    zoom = max(0, min(19, math.log2(180 / span)))
    figure.update_layout(map=dict(style=map_style, center=dict(lat=(south + north) / 2, lon=(west + east) / 2),
                                  zoom=zoom), height=380, margin=dict(l=0, r=0, t=0, b=0))
    return figure


def request_nearest_location(lat: float, lon: float, *, endpoint: str,
                             headers: dict[str, str] | None = None, timeout: float = 10) -> Any:
    """GET an API endpoint using lat and lon as query parameters."""
    response = requests.get(endpoint, params={"lat": lat, "lon": lon}, headers=headers, timeout=timeout)
    response.raise_for_status()
    try:
        return response.json()
    except ValueError:
        return response.text


def render_location_details(rows: pd.DataFrame, selector: str, lookup: Callable[[float, float], Any] | None,
                            key: str) -> None:
    if not any(is_geohash(node) for node in all_selectors(rows)):
        return
    st.subheader("Locations")
    show_all = st.checkbox("Show all visible locations", key=f"{key}_all_locations")
    cells, invalid = selector_locations(rows, None if show_all else selector)
    if invalid:
        st.warning("Invalid geohashes: " + ", ".join(invalid))
    if not cells:
        st.caption("This selector has no valid geohash location in the current view.")
        return
    show_basemap = st.checkbox("Show street map", value=True, key=f"{key}_street_map")
    st.plotly_chart(location_figure(cells, "open-street-map" if show_basemap else "white-bg"),
                    width="stretch", key=f"{key}_map")
    st.dataframe(pd.DataFrame([
        {"Geohash": cell.geohash, "Latitude": cell.latitude, "Longitude": cell.longitude,
         "South": cell.south, "West": cell.west, "North": cell.north, "East": cell.east}
        for _, cell in cells
    ]), hide_index=True, width="stretch", column_config={
        name: st.column_config.NumberColumn(format="%.7f")
        for name in ("Latitude", "Longitude", "South", "West", "North", "East")
    })
    st.download_button("Download polygons (GeoJSON)", data=json.dumps(location_geojson(cells)),
                       file_name="locations.geojson", mime="application/geo+json", key=f"{key}_geojson")

    st.markdown("**Nearest location**")
    if lookup is None:
        st.caption("Connect your lat/lon API to enable location lookup.")
        return
    by_selector = dict(cells)
    chosen = st.selectbox("Geohash center to look up", options=list(by_selector), format_func=display_name,
                          key=f"{key}_lookup_cell")
    cell = by_selector[chosen]
    result_key = f"{key}_location_result"
    if st.button("Look up nearest location", key=f"{key}_lookup"):
        try:
            with st.spinner("Looking up the geohash center…"):
                result = lookup(cell.latitude, cell.longitude)
            st.session_state[result_key] = (chosen, result)
        except Exception as error:
            st.session_state.pop(result_key, None)
            st.error(f"Location lookup failed: {error}")
    saved = st.session_state.get(result_key)
    if saved is not None and saved[0] == chosen:
        st.write(saved[1])


def render_selector_details(rows: pd.DataFrame, graph: nx.DiGraph, selector: str) -> None:
    st.subheader("Selector details")
    identifier, kind = selector_parts(selector)
    st.markdown(f"**{escape(identifier)}**")
    st.caption(kind)
    related = selector_relationships(rows, selector)
    first, second = st.columns(2)
    first.metric("Connections", len(set(graph.predecessors(selector)) | set(graph.successors(selector))))
    second.metric("Observations", f"{related['times seen'].sum():,}")
    st.caption(f"First seen {related['first seen'].min():%m/%d/%Y} · "
               f"Last seen {related['last seen'].max():%m/%d/%Y}")
    details = related.assign(
        Selector=related["TO"].where(related["FROM"] == selector, related["FROM"]),
        Direction=related["FROM"].eq(selector).map({True: "Outgoing", False: "Incoming"}),
    )
    st.dataframe(details[["Selector", "Direction", "Method", "times seen", "first seen", "last seen"]],
                 hide_index=True, width="stretch", column_config={
                     "Selector": st.column_config.TextColumn("Connected selector"),
                     "times seen": st.column_config.NumberColumn("Observations"),
                     "first seen": st.column_config.DateColumn("First seen", format="MM/DD/YYYY"),
                     "last seen": st.column_config.DateColumn("Last seen", format="MM/DD/YYYY"),
                 })


def render_relationship_explorer(data: pd.DataFrame, *, nearest_location_lookup: Callable[[float, float], Any] | None = None,
                                 key: str = "relationships") -> pd.DataFrame | None:
    """Render the explorer and return the visible, validated relationship rows."""
    try:
        rows = prepare_relationships(data)
    except ValueError as error:
        st.error(str(error))
        return

    hidden_key, methods_key, selection_key, graph_key = (f"{key}_{name}" for name in ("hidden", "methods", "selected", "graph"))
    selectors = all_selectors(rows)
    methods = sorted(rows["Method"].unique())
    if hidden_key in st.session_state:
        st.session_state[hidden_key] = [node for node in st.session_state[hidden_key] if node in selectors]
    if methods_key in st.session_state:
        st.session_state[methods_key] = [method for method in st.session_state[methods_key] if method in methods]

    filter_column, hidden_column = st.columns([1, 2])
    with filter_column:
        chosen_methods = st.multiselect("Methods", methods, default=methods if methods_key not in st.session_state else None,
                                        key=methods_key)
    with hidden_column:
        hidden = st.multiselect("Hidden selectors", selectors, format_func=display_name, key=hidden_key,
                                placeholder="Choose selectors to hide")

    visible = filter_relationships(rows, hidden, chosen_methods)
    available = all_selectors(visible)
    if not available:
        st.info("No relationships match the current filters. Restore a selector or change the methods to continue.")
        return visible.copy()

    graph = build_graph(visible)
    if st.session_state.get(selection_key) not in available:
        st.session_state[selection_key] = max(available, key=lambda node: (not is_geohash(node), graph.degree(node)))
    focus = st.selectbox("Selected selector", available, format_func=display_name, key=selection_key)

    def select_graph_node():
        event = st.session_state.get(graph_key, {})
        for point in reversed(event.get("selection", {}).get("points", [])):
            customdata = point.get("customdata")
            if customdata and customdata[0] in available:
                st.session_state[selection_key] = customdata[0]
                break

    def hide_selected():
        st.session_state[hidden_key] = list(dict.fromkeys([*st.session_state.get(hidden_key, []), focus]))

    stats = st.columns(4)
    for column, label, value in zip(stats, ("Visible selectors", "Relationships", "Observations", "Hidden"),
                                    (len(available), len(visible), int(visible["times seen"].sum()), len(hidden))):
        column.metric(label, f"{value:,}")

    graph_column, detail_column = st.columns([2, 1], gap="large")
    with graph_column:
        st.subheader("Relationship network")
        st.caption("Click a node to inspect it. Blue flows away from the selected selector, red flows toward it, "
                   "purple flows both ways. Arrowheads show the actual FROM → TO direction. "
                   "For other pairs, color is relative to the endpoint nearest the selected selector.")
        st.caption("Thicker edges show more observations between selectors. Larger nodes have more total observations. "
                   "Sizes use a logarithmic scale based on the current filters. Hover for exact counts.")
        show_counts = st.checkbox("Show observation counts on edges", key=f"{key}_show_counts")
        st.plotly_chart(graph_figure(graph, focus, show_counts=show_counts), key=graph_key, width="stretch", on_select=select_graph_node,
                        selection_mode="points", config={"displaylogo": False, "scrollZoom": True})
    with detail_column:
        render_selector_details(visible, graph, focus)
        st.button("Hide selected selector", key=f"{key}_hide_selected", on_click=hide_selected)

    render_location_details(visible, focus, nearest_location_lookup, key)
    return visible.copy()
