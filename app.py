import streamlit as st
import folium
from streamlit_folium import st_folium
from folium.plugins import Draw
from geopy.geocoders import Nominatim
import requests
from PIL import Image
from io import BytesIO
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
@st.cache_resource
def get_model():
    from pipeline import load_ai_model
    return load_ai_model()

st.set_page_config(
    layout="wide",
    page_title="Route Resilience Dashboard"
)

# ---------------- DARK THEME ----------------

st.markdown("""
<style>

.stApp {
    background-color: #0B1120;
    color: white;
}

h1,h2,h3 {
    color: #00E5FF;
}

[data-testid="metric-container"] {
    background-color: #1E293B;
    border-radius: 15px;
    padding: 20px;
    border: 1px solid #334155;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.markdown("""
# 🛰 Route Resilience Dashboard

### Occlusion-Robust Road Extraction & Criticality Analysis

AI + Graph Theory for Urban Mobility
""")

# ---------------- SIDEBAR ----------------

st.sidebar.header("🌍 Navigation")

search_query = st.sidebar.text_input(
    "Search City",
    "Hyderabad, India"
)

st.sidebar.markdown("---")

st.sidebar.header("⚙ Healing Controls")

healing_threshold = st.sidebar.slider(
    "MAX_DISTANCE",
    5.0,
    100.0,
    41.0
)

max_angle_error = st.sidebar.slider(
    "ANGLE_THRESHOLD",
    5.0,
    90.0,
    45.0
)

simulate_failure = st.sidebar.checkbox(
    "Simulate Critical Node Failure"
)

# ---------------- SESSION ----------------

if "bbox" not in st.session_state:
    st.session_state.bbox = None


@st.cache_data
def get_coordinates(query):
    geolocator = Nominatim(user_agent="road_app")

    try:
        location = geolocator.geocode(query)

        if location:
            return [location.latitude, location.longitude]

    except:
        pass

    return [17.3850, 78.4867]


center_coords = get_coordinates(search_query)

# ---------------- MAP ----------------

m = folium.Map(
    location=center_coords,
    zoom_start=15,
    tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    attr="Esri"
)

Draw(
    export=False,
    draw_options={
        'polyline': False,
        'polygon': False,
        'circle': False,
        'marker': False,
        'circlemarker': False,
        'rectangle': True
    }
).add_to(m)

map_data = st_folium(
    m,
    width=1200,
    height=400
)

if map_data and map_data.get("last_active_drawing"):

    geom = map_data["last_active_drawing"]["geometry"]["coordinates"][0]

    lons = [p[0] for p in geom]
    lats = [p[1] for p in geom]

    st.session_state.bbox = (
        f"{min(lons)},"
        f"{min(lats)},"
        f"{max(lons)},"
        f"{max(lats)}"
    )

# ---------------- PROCESS ----------------

if st.session_state.bbox:

    if st.button(
        "🚀 Extract Road Network",
        type="primary"
    ):

        progress = st.progress(0)

        progress.progress(20)

        url = (
            "https://server.arcgisonline.com/"
            "ArcGIS/rest/services/"
            "World_Imagery/MapServer/export?"
            f"bbox={st.session_state.bbox}"
            "&bboxSR=4326"
            "&imageSR=4326"
            "&size=512,512"
            "&format=jpg"
            "&f=image"
        )

        response = requests.get(url)

        satellite_img = Image.open(
            BytesIO(response.content)
        )

        img_array = np.array(satellite_img)

        progress.progress(50)

        from pipeline import process_and_heal_roads

        model = get_model()

        (
            binary_mask,
            graph,
            new_bridges,
            node_coords,
            centrality,
            critical_node,
            resilience,
            connectivity_ratio
        ) = process_and_heal_roads(
            img_array,
            model,
            healing_threshold,
            max_angle_error
        )

        progress.progress(100)

        critical_score = centrality[critical_node]
        # ---------------- KPIs ----------------

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Nodes",
            len(graph.nodes)
        )

        c2.metric(
            "Edges",
            len(graph.edges)
        )

        c3.metric(
            "Connectivity",
            f"{connectivity_ratio:.1%}"
        )

        c4.metric(
            "Criticality",
            f"{critical_score:.3f}"
        )

        # ---------------- SIMULATION ----------------

        st.metric(
            "Resilience Index",
            f"{resilience:.2f}"
        )

        # ---------------- TABS ----------------

        tab1, tab2, tab3 = st.tabs([
            "Extraction",
            "Criticality",
            "Statistics"
        ])

        with tab1:

            col1, col2 = st.columns(2)

            with col1:

                st.subheader(
                    "AI Binary Mask"
                )

                st.image(
                    (binary_mask * 255).astype(np.uint8),
                    use_container_width=True
                )

            with col2:

                st.subheader(
                    "Road Graph"
                )

                fig, ax = plt.subplots(
                    figsize=(8, 8)
                )

                ax.imshow(
                    np.zeros((512, 512)),
                    cmap="gray"
                )

                for s, e in graph.edges():

                    if 'pts' in graph[s][e]:

                        pts = graph[s][e]['pts']

                        ax.plot(
                            pts[:,1],
                            pts[:,0],
                            'lime',
                            linewidth=2
                        )

                for node, coords in node_coords.items():

                    if node == critical_node:

                        ax.scatter(
                            coords[1],
                            coords[0],
                            s=200,
                            c="yellow",
                            edgecolors="red",
                            linewidth=2
                        )

                    else:

                        ax.scatter(
                            coords[1],
                            coords[0],
                            s=25,
                            c="red"
                        )

                ax.axis("off")

                st.pyplot(fig)

        with tab2:

            fig, ax = plt.subplots(
                figsize=(8,8)
            )

            ax.imshow(
                np.zeros((512,512)),
                cmap="gray"
            )

            for node, coords in node_coords.items():
                score = centrality.get(node, 0)

                ax.scatter(
                    coords[1],
                    coords[0],
                    s=score * 5000 + 20,
                    c="red",
                    alpha=0.7
                )

            ax.axis("off")

            st.pyplot(fig)

        with tab3:

            top_nodes = sorted(
                centrality.items(),
                key=lambda x: x[1],
                reverse=True
            )[:10]

            df = pd.DataFrame(
                top_nodes,
                columns=[
                    "Critical Node",
                    "Betweenness Score"
                ]
            )

            st.dataframe(
                df,
                use_container_width=True
            )