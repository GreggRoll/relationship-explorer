"""Standalone demo of the reusable relationship explorer."""

from functools import partial
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from relationship_explorer import render_relationship_explorer, request_nearest_location


def main() -> None:
    st.set_page_config(page_title="Relationship Explorer", page_icon="🕸️", layout="wide")
    st.title("Relationship Explorer")
    st.caption("Explore connections between selectors, inspect observation history and map geohash locations.")

    with st.sidebar:
        st.header("Data source")
        uploaded = st.file_uploader("Upload relationship CSV", type="csv")
        st.caption("The sample dataset is loaded by default.")
        st.header("Location API")

        def clear_location_result() -> None:
            st.session_state.pop("relationships_location_result", None)

        endpoint = st.text_input("Nearest-location endpoint", value=os.getenv("NEAREST_LOCATION_URL", ""),
                                 placeholder="https://example.com/nearest", on_change=clear_location_result)
        st.caption("The demo sends a GET request with lat and lon query parameters when you request a lookup.")

    source = uploaded if uploaded is not None else Path(__file__).with_name("sample_dataset.csv")
    try:
        data = pd.read_csv(source, dtype={"TO": "string", "FROM": "string"})
    except (OSError, ValueError) as error:
        st.error(f"Could not read the relationship dataset: {error}")
        return

    lookup = partial(request_nearest_location, endpoint=endpoint.strip()) if endpoint.strip() else None
    render_relationship_explorer(data, nearest_location_lookup=lookup)


if __name__ == "__main__":
    main()
