import io
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
import pandas as pd
import pydeck as pdk
from pyproj import Transformer
import streamlit as st

try:
    import pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False


class UgandaCoordinateBatchConverter:
    """
    Interactive batch coordinate conversion engine for Uganda
    supporting Arc 1960, WGS 84, ITRF, and UTM coordinate systems,
    with CSV/PDF ingestion, data cleaning, plotting, interactive map, and KML export.
    """

    SYSTEM_REGISTRY = {
        1: {"name": "Arc 1960 / UTM Zone 35N", "epsg": 21095, "key": "arc1960_utm35n"},
        2: {"name": "Arc 1960 / UTM Zone 36N", "epsg": 21096, "key": "arc1960_utm36n"},
        3: {"name": "WGS 84 / Geographic (Lat/Lon)", "epsg": 4326, "key": "wgs84_geographic"},
        4: {"name": "WGS 84 / UTM Zone 35N", "epsg": 32635, "key": "wgs84_utm35n"},
        5: {"name": "WGS 84 / UTM Zone 36N", "epsg": 32636, "key": "wgs84_utm36n"},
        6: {"name": "ITRF Frame", "epsg": 9033, "key": "itrf"}
    }

    def __init__(self, source_epsg: int, target_epsg: int):
        self.source_epsg = source_epsg
        self.target_epsg = target_epsg
        self.transformer = Transformer.from_crs(
            f"EPSG:{self.source_epsg}",
            f"EPSG:{self.target_epsg}",
            always_xy=True
        )
        self._to_wgs84 = Transformer.from_crs(
            f"EPSG:{self.target_epsg}",
            "EPSG:4326",
            always_xy=True
        )

    def _load_data(self, file_path, file_format: str, pdf_page: int = 0) -> pd.DataFrame:
        """Loads raw coordinate rows from a CSV or PDF file/upload."""
        file_format = file_format.lower()

        if file_format == "csv":
            return pd.read_csv(file_path)

        if file_format == "pdf":
            if not PDF_SUPPORT:
                raise ImportError("pdfplumber is required for PDF parsing. Run 'pip install pdfplumber'.")
            with pdfplumber.open(file_path) as pdf:
                if pdf_page < 0 or pdf_page >= len(pdf.pages):
                    raise ValueError(f"PDF page {pdf_page} out of range (0 to {len(pdf.pages) - 1}).")
                table = pdf.pages[pdf_page].extract_table()
                if table and len(table) > 1:
                    return pd.DataFrame(table[1:], columns=table[0])
                raise ValueError("No valid structured tables found on the selected PDF page.")

        raise ValueError("Unsupported format. Please specify 'csv' or 'pdf'.")

    def clean_and_transform(self, df: pd.DataFrame, x_column: str, y_column: str):
        """Cleans coordinate columns, drops invalid rows, and transforms in batch."""
        df = df.copy()
        df.columns = df.columns.str.strip()
        x_col = x_column.strip()
        y_col = y_column.strip()

        df[x_col] = pd.to_numeric(df[x_col], errors="coerce")
        df[y_col] = pd.to_numeric(df[y_col], errors="coerce")

        initial_count = len(df)
        df_clean = df.dropna(subset=[x_col, y_col]).copy()
        dropped_count = initial_count - len(df_clean)

        if len(df_clean) > 0:
            x_converted, y_converted = self.transformer.transform(
                df_clean[x_col].values,
                df_clean[y_col].values
            )
            df_clean["Converted_X_Longitude"] = x_converted
            df_clean["Converted_Y_Latitude"] = y_converted

            # Always compute WGS84 Lon/Lat for interactive map & Google Earth KML verification
            lon_wgs, lat_wgs = self._to_wgs84.transform(
                df_clean["Converted_X_Longitude"].values,
                df_clean["Converted_Y_Latitude"].values
            )
            df_clean["Map_Lon_WGS84"] = lon_wgs
            df_clean["Map_Lat_WGS84"] = lat_wgs

        return df_clean, dropped_count

    def build_plot(
        self,
        df: pd.DataFrame,
        x_col: str = "Converted_X_Longitude",
        y_col: str = "Converted_Y_Latitude"
    ):
        """Builds a matplotlib scatter plot of the converted coordinates."""
        is_geographic = self.target_epsg == 4326
        x_label = "Longitude (degrees)" if is_geographic else f"Easting / X (EPSG:{self.target_epsg})"
        y_label = "Latitude (degrees)" if is_geographic else f"Northing / Y (EPSG:{self.target_epsg})"

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(df[x_col], df[y_col], s=14, alpha=0.75, edgecolors="none")

        ax.scatter(
            df[x_col].iloc[0], df[y_col].iloc[0],
            color="green", s=45, zorder=4, label="First point"
        )
        if len(df) > 1:
            ax.scatter(
                df[x_col].iloc[-1], df[y_col].iloc[-1],
                color="red", s=45, zorder=4, label="Last point"
            )

        ax.set_title(f"EPSG:{self.source_epsg} -> EPSG:{self.target_epsg} (n={len(df)})")
        ax.set_xlabel(x_label)
        ax.set_ylabel(y_label)
        ax.grid(True, linestyle="--", alpha=0.4)
        if not is_geographic:
            ax.set_aspect("equal", adjustable="box")
            ax.ticklabel_format(style="plain", useOffset=False)
        ax.legend()
        plt.tight_layout()
        return fig

    def build_pydeck_map(self, df: pd.DataFrame, show_path: bool = True) -> pdk.Deck:
        """Builds an interactive PyDeck map using converted coordinates projected to WGS84."""
        center_lat = float(df["Map_Lat_WGS84"].mean())
        center_lon = float(df["Map_Lon_WGS84"].mean())

        plot_df = df.copy()
        for col in plot_df.columns:
            if plot_df[col].dtype == object:
                plot_df[col] = plot_df[col].astype(str)

        layers = [
            pdk.Layer(
                "ScatterplotLayer",
                data=plot_df,
                get_position=["Map_Lon_WGS84", "Map_Lat_WGS84"],
                get_radius=6,
                radius_min_pixels=4,
                radius_max_pixels=12,
                get_fill_color=[220, 38, 38, 210],
                pickable=True,
            )
        ]

        if show_path and len(plot_df) > 1:
            coords_path = plot_df[["Map_Lon_WGS84", "Map_Lat_WGS84"]].values.tolist()
            path_data = [{"path": coords_path}]
            layers.append(
                pdk.Layer(
                    "PathLayer",
                    data=path_data,
                    get_path="path",
                    get_width=3,
                    width_min_pixels=2,
                    get_color=[37, 99, 235, 180],
                )
            )

        tooltip = {
            "html": "<b>ID:</b> {ID}<br/><b>Desc:</b> {Description}<br/><b>Elev:</b> {Elevation} m<br/><b>Lon:</b> {Map_Lon_WGS84}<br/><b>Lat:</b> {Map_Lat_WGS84}",
            "style": {"backgroundColor": "#1f2937", "color": "white", "fontSize": "12px"}
        }

        view_state = pdk.ViewState(
            latitude=center_lat,
            longitude=center_lon,
            zoom=15,
            pitch=0
        )

        return pdk.Deck(
            layers=layers,
            initial_view_state=view_state,
            tooltip=tooltip,
            map_style=None
        )

    @staticmethod
    def to_kml_bytes(df: pd.DataFrame, doc_name: str = "Converted Survey Coordinates") -> bytes:
        """Exports converted points to a KML file so they can be opened in Google Earth."""
        kml = ET.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
        doc = ET.SubElement(kml, "Document")
        ET.SubElement(doc, "name").text = doc_name

        for idx, row in df.iterrows():
            pm = ET.SubElement(doc, "Placemark")
            pt_id = row["ID"] if "ID" in df.columns else idx + 1
            desc_val = row["Description"] if "Description" in df.columns else ""
            elev_val = row["Elevation"] if "Elevation" in df.columns else 0

            ET.SubElement(pm, "name").text = f"Point {pt_id} ({desc_val})" if desc_val else f"Point {pt_id}"
            ET.SubElement(pm, "description").text = (
                f"Converted X: {row['Converted_X_Longitude']}, "
                f"Converted Y: {row['Converted_Y_Latitude']}, "
                f"Elevation: {elev_val} m"
            )
            point = ET.SubElement(pm, "Point")
            ET.SubElement(point, "coordinates").text = (
                f"{row['Map_Lon_WGS84']},{row['Map_Lat_WGS84']},{elev_val}"
            )

        xml_str = ET.tostring(kml, encoding="utf-8", xml_declaration=True)
        return xml_str


# ==========================================
# STREAMLIT APP
# ==========================================
st.set_page_config(
    page_title="Uganda Batch Coordinate Converter",
    layout="wide"
)

st.title("Uganda Batch Coordinate Converter")
st.caption("Batch convert coordinates across Arc 1960, WGS 84, ITRF, and UTM (Zones 35N & 36N) from CSV or PDF.")

registry = UgandaCoordinateBatchConverter.SYSTEM_REGISTRY
option_keys = list(registry.keys())


def format_system(opt_key: int) -> str:
    item = registry[opt_key]
    return f"{item['name']} (EPSG:{item['epsg']})"


with st.sidebar:
    st.header("1. Coordinate Systems")
    source_key = st.selectbox(
        "Source Coordinate System",
        options=option_keys,
        index=1,  # Arc 1960 / UTM Zone 36N
        format_func=format_system
    )
    target_key = st.selectbox(
        "Target Coordinate System",
        options=option_keys,
        index=4,  # WGS 84 / UTM Zone 36N
        format_func=format_system
    )

    st.header("2. Upload Data")
    uploaded_file = st.file_uploader("Upload a CSV or PDF file", type=["csv", "pdf"])

    pdf_page = 0
    if uploaded_file is not None and uploaded_file.name.lower().endswith(".pdf"):
        pdf_page = st.number_input("PDF Page Number (0-indexed)", min_value=0, value=0, step=1)

if uploaded_file is None:
    st.info("Upload a CSV or PDF file in the sidebar to preview columns and run a batch conversion.")
    st.stop()

file_ext = uploaded_file.name.lower().split(".")[-1]
converter = UgandaCoordinateBatchConverter(
    source_epsg=registry[source_key]["epsg"],
    target_epsg=registry[target_key]["epsg"]
)

try:
    uploaded_file.seek(0)
    preview_df = converter._load_data(uploaded_file, file_format=file_ext, pdf_page=int(pdf_page))
    preview_df.columns = preview_df.columns.str.strip()
except Exception as e:
    st.error(f"Could not read file: {e}")
    st.stop()

st.subheader("Data Preview")
st.dataframe(preview_df.head(10), use_container_width=True)

columns = list(preview_df.columns)
col1, col2 = st.columns(2)
with col1:
    default_x_idx = columns.index("Easting") if "Easting" in columns else 0
    x_col = st.selectbox("Select X / Easting / Longitude Column", options=columns, index=default_x_idx)
with col2:
    default_y_idx = columns.index("Northing") if "Northing" in columns else (1 if len(columns) > 1 else 0)
    y_col = st.selectbox("Select Y / Northing / Latitude Column", options=columns, index=default_y_idx)

if st.button("Convert Coordinates", type="primary"):
    with st.spinner("Cleaning data and transforming coordinates..."):
        try:
            uploaded_file.seek(0)
            raw_df = converter._load_data(uploaded_file, file_format=file_ext, pdf_page=int(pdf_page))
            df_clean, dropped_count = converter.clean_and_transform(
                raw_df,
                x_column=x_col,
                y_column=y_col
            )
        except Exception as e:
            st.error(f"Conversion failed: {e}")
            st.stop()

        if len(df_clean) == 0:
            st.error("No valid numeric coordinate rows found in the selected columns.")
            st.stop()

        st.session_state["converted_df"] = df_clean
        st.session_state["dropped_count"] = dropped_count
        st.session_state["source_epsg"] = converter.source_epsg
        st.session_state["target_epsg"] = converter.target_epsg

if "converted_df" in st.session_state:
    result_df = st.session_state["converted_df"]
    dropped = st.session_state["dropped_count"]
    active_converter = UgandaCoordinateBatchConverter(
        source_epsg=st.session_state["source_epsg"],
        target_epsg=st.session_state["target_epsg"]
    )

    st.success(f"Converted {len(result_df)} points ({dropped} invalid/non-numeric rows skipped).")
    st.subheader("Converted Coordinates")
    st.dataframe(result_df, use_container_width=True)

    dl_col1, dl_col2, dl_col3 = st.columns(3)
    with dl_col1:
        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Converted CSV",
            data=csv_bytes,
            file_name="converted_coordinates.csv",
            mime="text/csv"
        )

    with dl_col2:
        kml_bytes = active_converter.to_kml_bytes(
            result_df,
            doc_name=f"EPSG_{active_converter.source_epsg}_to_{active_converter.target_epsg}"
        )
        st.download_button(
            label="Download KML for Google Earth",
            data=kml_bytes,
            file_name="converted_coordinates.kml",
            mime="application/vnd.google-earth.kml+xml"
        )

    st.subheader("Interactive Map Verification (Converted Coordinates)")
    show_line = st.checkbox("Connect points as survey path", value=True)
    deck = active_converter.build_pydeck_map(result_df, show_path=show_line)
    st.pydeck_chart(deck, use_container_width=True)

    st.subheader("Cartesian Plot (Target CRS)")
    fig = active_converter.build_plot(result_df)
    st.pyplot(fig, use_container_width=True)

    png_buffer = io.BytesIO()
    fig.savefig(png_buffer, format="png", dpi=200)
    png_buffer.seek(0)
    plt.close(fig)

    with dl_col3:
        st.download_button(
            label="Download Cartesian Plot (PNG)",
            data=png_buffer,
            file_name="converted_coordinates_plot.png",
            mime="image/png"
        )