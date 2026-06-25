
import torch
import numpy as np
import segmentation_models_pytorch as smp
import albumentations as A
from albumentations.pytorch import ToTensorV2
from skimage.morphology import (
    skeletonize,
    binary_closing,
    disk,
    dilation
)
import sknw
from scipy.spatial import distance, KDTree
import math
import networkx as nx

# ------------------------------------------------
# DEVICE
# ------------------------------------------------

DEVICE = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

# ------------------------------------------------
# PREPROCESSING
# ------------------------------------------------

TRANSFORM = A.Compose([
    A.Resize(512, 512),
    A.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225)
    ),
    ToTensorV2(),
])


# ------------------------------------------------
# LOAD MODEL
# ------------------------------------------------

def load_ai_model(
        weights_path="weights/best_road_extractor.pth"):

    print(f"Loading AI Model on {DEVICE}")

    model = smp.UnetPlusPlus(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=3,
        classes=1
    )

    model.load_state_dict(
        torch.load(
            weights_path,
            map_location=DEVICE
        )
    )

    model.to(DEVICE)
    model.eval()

    return model


# ------------------------------------------------
# MAIN PIPELINE
# ------------------------------------------------

def process_and_heal_roads(
        image_array,
        model,
        healing_threshold=41.0,
        max_angle_error=45.0):

    # ---------------- AI INFERENCE ----------------

    tensor_img = TRANSFORM(
        image=image_array
    )['image'].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prediction = model(tensor_img)
        pred_mask = torch.sigmoid(
            prediction
        ).squeeze().cpu().numpy()

    binary_mask = (
        pred_mask > 0.5
    ).astype(np.uint8)

    # ---------------- MORPHOLOGY ----------------

    binary_mask = dilation(
        binary_mask,
        disk(2)
    )

    binary_mask = binary_closing(
        binary_mask,
        disk(3)
    )

    # ---------------- SKELETON ----------------

    skeleton = skeletonize(
        binary_mask
    ).astype(np.uint16)

    graph = sknw.build_sknw(skeleton)

    node_coords = {
        node: graph.nodes[node]['o']
        for node in graph.nodes()
    }

    dead_ends = [
        node
        for node, degree
        in dict(graph.degree()).items()
        if degree == 1
    ]

    new_bridges = []

    # ---------------- DIRECTION ----------------

    def get_road_direction(
            node,
            graph,
            coords):

        neighbor = list(
            graph.neighbors(node)
        )[0]

        pts = graph[node][neighbor].get(
            'pts',
            []
        )

        if len(pts) < 2:
            return (0, 0)

        step = min(
            5,
            max(1, len(pts) - 1)
        )

        dist_start = distance.euclidean(
            coords[node],
            pts[0]
        )

        dist_end = distance.euclidean(
            coords[node],
            pts[-1]
        )

        if dist_start < dist_end:
            p1, p2 = pts[0], pts[step]
        else:
            p1, p2 = pts[-1], pts[-(step + 1)]

        dy = p1[0] - p2[0]
        dx = p1[1] - p2[1]

        length = math.hypot(dx, dy)

        if length == 0:
            return (0, 0)

        return dx / length, dy / length

    # ---------------- KD TREE ----------------

    if dead_ends:

        end_coords = [
            node_coords[n]
            for n in dead_ends
        ]

        tree_endpoints = KDTree(
            end_coords
        )

        edge_pixels = []

        for u, v, data in graph.edges(data=True):

            pts = data.get(
                'pts',
                []
            )

            for i in range(
                    0,
                    len(pts),
                    5):

                edge_pixels.append(
                    (
                        pts[i][0],
                        pts[i][1]
                    )
                )

        tree_edges = (
            KDTree(edge_pixels)
            if edge_pixels
            else None
        )

        connected = set()

        for node_a in dead_ends:

            if node_a in connected:
                continue

            coord_a = node_coords[node_a]

            dir_a = get_road_direction(
                node_a,
                graph,
                node_coords
            )

            neighbors = tree_endpoints.query_ball_point(
                coord_a,
                healing_threshold
            )

            snapped = False

            for j in neighbors:

                node_b = dead_ends[j]

                if node_a == node_b:
                    continue

                if node_b in connected:
                    continue

                if graph.has_edge(
                        node_a,
                        node_b):
                    continue

                coord_b = node_coords[node_b]

                dir_b = get_road_direction(
                    node_b,
                    graph,
                    node_coords
                )

                dx = coord_b[1] - coord_a[1]
                dy = coord_b[0] - coord_a[0]

                length = math.hypot(
                    dx,
                    dy
                )

                if length == 0:
                    continue

                vec_ab = (
                    dx / length,
                    dy / length
                )

                vec_ba = (
                    -vec_ab[0],
                    -vec_ab[1]
                )

                dot_a = (
                    dir_a[0] * vec_ab[0]
                    +
                    dir_a[1] * vec_ab[1]
                )

                dot_b = (
                    dir_b[0] * vec_ba[0]
                    +
                    dir_b[1] * vec_ba[1]
                )

                angle_a = math.degrees(
                    math.acos(
                        max(-1, min(1, dot_a))
                    )
                )

                angle_b = math.degrees(
                    math.acos(
                        max(-1, min(1, dot_b))
                    )
                )

                if (
                        angle_a < max_angle_error
                        and
                        angle_b < max_angle_error):

                    bridge_pts = np.array([
                        coord_a,
                        coord_b
                    ])

                    graph.add_edge(
                        node_a,
                        node_b,
                        weight=length,
                        pts=bridge_pts
                    )

                    new_bridges.append(
                        (
                            coord_a,
                            coord_b
                        )
                    )

                    connected.add(node_a)
                    connected.add(node_b)

                    snapped = True
                    break

            # -------- MID ROAD SNAPPING --------

            if (
                    not snapped
                    and tree_edges is not None):

                dist_, idx = tree_edges.query(
                    coord_a,
                    distance_upper_bound=
                    healing_threshold
                )

                if dist_ != float('inf'):

                    target = edge_pixels[idx]

                    dx = target[1] - coord_a[1]
                    dy = target[0] - coord_a[0]

                    length = math.hypot(
                        dx,
                        dy
                    )

                    if length > 0:

                        vec = (
                            dx / length,
                            dy / length
                        )

                        dot = (
                            dir_a[0] * vec[0]
                            +
                            dir_a[1] * vec[1]
                        )

                        angle = math.degrees(
                            math.acos(
                                max(-1, min(1, dot))
                            )
                        )

                        if angle < max_angle_error:

                            new_node = (
                                max(graph.nodes())
                                + 1
                            )

                            graph.add_node(
                                new_node,
                                o=np.array(target)
                            )

                            graph.add_edge(
                                node_a,
                                new_node,
                                weight=length,
                                pts=np.array([
                                    coord_a,
                                    target
                                ])
                            )

                            node_coords[new_node] = np.array(
                                target
                            )

                            new_bridges.append(
                                (
                                    coord_a,
                                    target
                                )
                            )

    # ---------------- CENTRALITY ----------------

    centrality = nx.betweenness_centrality(
        graph
    )

    critical_node = max(
        centrality,
        key=centrality.get
    )

    # ---------------- CONNECTIVITY ----------------

    largest = max(
        nx.connected_components(graph),
        key=len
    )

    connectivity_ratio = (
        len(largest)
        /
        len(graph.nodes)
    )

    # ---------------- RESILIENCE ----------------

    resilience = 1.0

    try:

        G2 = graph.copy()

        G2.remove_node(
            critical_node
        )

        if nx.is_connected(G2):

            before = nx.average_shortest_path_length(
                graph
            )

            after = nx.average_shortest_path_length(
                G2
            )

            resilience = before / after

    except:
        pass

    return (
        binary_mask,
        graph,
        new_bridges,
        node_coords,
        centrality,
        critical_node,
        resilience,
        connectivity_ratio
    )
