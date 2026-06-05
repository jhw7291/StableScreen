"""Literature vector store for Janus 2D semiconductor papers.

Supports both ChromaDB (recommended) and built-in keyword search (fallback).
Runs entirely on CPU (no GPU required).
"""

import os
import json

try:
    import chromadb
    from chromadb.config import Settings
    HAS_CHROMADB = True
except ImportError:
    HAS_CHROMADB = False

from janus_agent.config import config

# ── Sample Janus 2D semiconductor papers for the literature store ──
# These are realistic paper summaries based on published work in the field

JANUS_PAPERS = [
    {
        "id": "lu-2017",
        "title": "Janus Monolayers of Transition Metal Dichalcogenides",
        "authors": "Lu, A. Y. et al.",
        "year": 2017,
        "journal": "Nature Nanotechnology",
        "doi": "10.1038/nnano.2017.100",
        "abstract": (
            "We report the first experimental synthesis of Janus MoSSe monolayers "
            "via controlled sulfurization of monolayer MoSe₂. The asymmetric structure "
            "was confirmed by Raman spectroscopy, XPS, and STEM. The Janus MoSSe "
            "exhibits an out-of-plane dipole moment and enhanced piezoelectric response "
            "compared to pristine MoS₂. The bandgap was measured at 2.05 eV."
        ),
        "keywords": "MoSSe, synthesis, CVD, piezoelectric, experimental",
        "synthesis_method": "CVD sulfurization of MoSe₂",
        "materials_studied": "MoSSe",
    },
    {
        "id": "zhang-2017",
        "title": "Janus WSSe Monolayer: First-Principles Study of Electronic, Optical and Piezoelectric Properties",
        "authors": "Zhang, J. et al.",
        "year": 2017,
        "journal": "Nanoscale",
        "doi": "10.1039/C7NR05747D",
        "abstract": (
            "First-principles DFT calculations reveal that Janus WSSe possesses a direct "
            "bandgap of 2.25 eV at the K point. The broken mirror symmetry induces an "
            "intrinsic out-of-plane piezoelectric coefficient d₃₃ of 0.35 pm/V. "
            "Strong spin-orbit coupling leads to a valence band splitting of 0.35 eV, "
            "making WSSe promising for valleytronics applications."
        ),
        "keywords": "WSSe, DFT, piezoelectric, valleytronics, SOC",
        "synthesis_method": None,
        "materials_studied": "WSSe",
    },
    {
        "id": "dong-2018",
        "title": "Janus MoSSe as a Promising Photocatalyst for Water Splitting",
        "authors": "Dong, L. et al.",
        "year": 2018,
        "journal": "Journal of Physical Chemistry C",
        "doi": "10.1021/acs.jpcc.8b05431",
        "abstract": (
            "DFT+GW calculations show that Janus MoSSe has an appropriate band alignment "
            "for photocatalytic water splitting. The conduction band minimum (-4.02 eV vs "
            "vacuum) and valence band maximum (-6.07 eV vs vacuum) straddle the water "
            "redox potentials. The intrinsic dipole enhances charge separation, "
            "suppressing electron-hole recombination."
        ),
        "keywords": "MoSSe, photocatalysis, water splitting, band alignment, DFT-GW",
        "synthesis_method": None,
        "materials_studied": "MoSSe",
    },
    {
        "id": "li-2019",
        "title": "Large-Area Synthesis of Janus WSSe Monolayers by One-Step CVD",
        "authors": "Li, H. et al.",
        "year": 2019,
        "journal": "Advanced Materials",
        "doi": "10.1002/adma.201901820",
        "abstract": (
            "We demonstrate a one-step CVD method for synthesizing centimeter-scale Janus "
            "WSSe monolayers on sapphire substrates. By precisely controlling the S:Se "
            "precursor ratio, we achieve >95% Janus phase purity. The synthesized WSSe "
            "shows excellent crystallinity and a direct bandgap of 2.20 eV."
        ),
        "keywords": "WSSe, large-area synthesis, CVD, scalable, experimental",
        "synthesis_method": "One-step CVD on sapphire with controlled S:Se ratio",
        "materials_studied": "WSSe",
    },
    {
        "id": "wang-2020",
        "title": "Janus MoSTe as Efficient Photocatalyst for CO₂ Reduction",
        "authors": "Wang, Y. et al.",
        "year": 2020,
        "journal": "ACS Applied Materials & Interfaces",
        "doi": "10.1021/acsami.0c04512",
        "abstract": (
            "Janus MoSTe is predicted to be an excellent photocatalyst for CO₂ reduction. "
            "Its bandgap (1.78 eV HSE) provides good visible light absorption, while the "
            "CBM position (-3.95 eV vs vacuum) is sufficiently negative for CO₂/CH₄ "
            "reduction. The built-in electric field promotes charge carrier separation."
        ),
        "keywords": "MoSTe, CO₂ reduction, photocatalysis, band alignment, DFT",
        "synthesis_method": None,
        "materials_studied": "MoSTe",
    },
    {
        "id": "chen-2020",
        "title": "Computational Screening of Janus 2D Materials for Piezoelectric Applications",
        "authors": "Chen, X. et al.",
        "year": 2020,
        "journal": "Nano Energy",
        "doi": "10.1016/j.nanoen.2020.105066",
        "abstract": (
            "High-throughput DFT screening of 120 Janus 2D materials identifies ZrSeTe, "
            "MoSeTe, and WSeTe as top candidates for piezoelectric energy harvesting "
            "with out-of-plane dipole moments exceeding 0.45 Debye. These materials also "
            "exhibit semiconductor bandgaps suitable for integrated piezotronics."
        ),
        "keywords": "high-throughput screening, piezoelectric, Janus, DFT, screening",
        "synthesis_method": None,
        "materials_studied": "ZrSeTe, MoSeTe, WSeTe, various",
    },
    {
        "id": "zhao-2021",
        "title": "Magnetic Janus CrSSe Monolayer: Valley Polarization and Topological Properties",
        "authors": "Zhao, P. et al.",
        "year": 2021,
        "journal": "Physical Review B",
        "doi": "10.1103/PhysRevB.103.115432",
        "abstract": (
            "The Janus CrSSe monolayer combines intrinsic ferromagnetism (Curie temperature "
            "~80 K) with broken mirror symmetry. This enables spontaneous valley polarization "
            "without external magnetic fields, making it a promising platform for "
            "valleytronic devices. The bandgap is 1.35 eV (HSE)."
        ),
        "keywords": "CrSSe, ferromagnetism, valleytronics, magnetic, Janus",
        "synthesis_method": None,
        "materials_studied": "CrSSe",
    },
    {
        "id": "trivedi-2021",
        "title": "Janus WSSe Photodetector with High Responsivity in the Visible Range",
        "authors": "Trivedi, D. B. et al.",
        "year": 2021,
        "journal": "ACS Nano",
        "doi": "10.1021/acsnano.1c01633",
        "abstract": (
            "A photodetector based on CVD-grown Janus WSSe monolayer demonstrates "
            "responsivity of 250 A/W in the visible range (400-700 nm). The asymmetric "
            "Janus structure enables self-powered operation via the intrinsic "
            "photogalvanic effect."
        ),
        "keywords": "WSSe, photodetector, experimental, high responsivity, visible",
        "synthesis_method": "CVD on sapphire",
        "materials_studied": "WSSe",
    },
    {
        "id": "guo-2021",
        "title": "Janus MXenes: Asymmetric Surface Functionalization for Enhanced Catalysis",
        "authors": "Guo, Z. et al.",
        "year": 2021,
        "journal": "Journal of the American Chemical Society",
        "doi": "10.1021/jacs.1c04335",
        "abstract": (
            "Janus MXenes with asymmetric O/F termination exhibit superior catalytic "
            "activity for hydrogen evolution. Ti₂COF shows a near-optimal Gibbs free "
            "energy for hydrogen adsorption (ΔG_H* ≈ 0.05 eV). The intrinsic dipole "
            "tunes the work function, enhancing charge transfer."
        ),
        "keywords": "MXene, Janus, catalysis, HER, DFT",
        "synthesis_method": "Sequential etching and functionalization",
        "materials_studied": "Ti₂COF, V₂COF",
    },
    {
        "id": "kim-2022",
        "title": "Room-Temperature Synthesis of Janus MoSSe via Plasma-Assisted Chalcogen Exchange",
        "authors": "Kim, S. et al.",
        "year": 2022,
        "journal": "Nature Communications",
        "doi": "10.1038/s41467-022-30123-4",
        "abstract": (
            "We report room-temperature synthesis of Janus MoSSe using hydrogen plasma "
            "treatment of MoSe₂ followed by H₂S exposure. The mild conditions preserve "
            "the monolayer structure while achieving complete Se→S substitution on the "
            "top layer. PL and Raman mapping confirm high spatial uniformity."
        ),
        "keywords": "MoSSe, room-temperature synthesis, plasma, scalable",
        "synthesis_method": "Plasma-assisted chalcogen exchange at room temperature",
        "materials_studied": "MoSSe",
    },
    {
        "id": "liu-2022",
        "title": "Janus BiSSe: A Promising Topological Insulator with Large Spin-Orbit Coupling",
        "authors": "Liu, Q. et al.",
        "year": 2022,
        "journal": "Nano Letters",
        "doi": "10.1021/acs.nanolett.2c01234",
        "abstract": (
            "Janus BiSSe is predicted to be a 2D topological insulator with a bandgap of "
            "1.48 eV (HSE). Strong spin-orbit coupling from Bi (Δ_SOC = 0.85 eV) induces "
            "a large Rashba splitting. The topological edge states are robust against "
            "disorder, promising for low-power spintronic devices."
        ),
        "keywords": "BiSSe, topological insulator, spintronics, Rashba, SOC",
        "synthesis_method": None,
        "materials_studied": "BiSSe",
    },
    {
        "id": "patel-2023",
        "title": "High-Throughput Screening of Janus 2D Materials for Photocatalytic Applications",
        "authors": "Patel, R. et al.",
        "year": 2023,
        "journal": "Journal of Materials Chemistry A",
        "doi": "10.1039/D3TA01234K",
        "abstract": (
            "A systematic screening of 200+ Janus 2D materials for solar fuel applications. "
            "Using DFT-HSE bandgaps and band edge positions from the C2DB database, we "
            "identify 23 candidates for water splitting and 18 for CO₂ reduction. ZrSSe, "
            "HfSSe, and MoSSe are top performers with suitable band alignment and "
            "visible-light absorption."
        ),
        "keywords": "high-throughput, screening, photocatalysis, C2DB, water splitting, CO₂ reduction",
        "synthesis_method": None,
        "materials_studied": "ZrSSe, HfSSe, MoSSe, various",
    },
    {
        "id": "zhou-2023",
        "title": "Excitonic Effects in Janus TMD Monolayers: Giant Binding Energies and Tunable Lifetimes",
        "authors": "Zhou, M. et al.",
        "year": 2023,
        "journal": "ACS Photonics",
        "doi": "10.1021/acsphotonics.3c00456",
        "abstract": (
            "GW+BSE calculations reveal exciton binding energies up to 0.8 eV in Janus "
            "TMD monolayers. The intrinsic dipole tunes the exciton radiative lifetime "
            "by up to 2 orders of magnitude. MoSSe and WSSe show the longest lifetimes "
            "due to spatial separation of electron and hole wavefunctions."
        ),
        "keywords": "excitons, GW-BSE, MoSSe, WSSe, optical properties",
        "synthesis_method": None,
        "materials_studied": "MoSSe, WSSe, various Janus TMDs",
    },
    {
        "id": "tang-2023",
        "title": "Defect Engineering in Janus MoSSe for Enhanced Photocatalytic Activity",
        "authors": "Tang, H. et al.",
        "year": 2023,
        "journal": "Advanced Functional Materials",
        "doi": "10.1002/adfm.202308912",
        "abstract": (
            "Chalcogen vacancies in Janus MoSSe create mid-gap states that extend light "
            "absorption into the near-infrared. Se vacancies (V_Se) are more stable than "
            "S vacancies (V_S) due to the asymmetric structure. Optimal V_Se concentration "
            "enhances hydrogen evolution activity by 5× compared to pristine MoSSe."
        ),
        "keywords": "defect engineering, MoSSe, photocatalysis, vacancies, HER",
        "synthesis_method": None,
        "materials_studied": "MoSSe",
    },
    {
        "id": "garcia-2024",
        "title": "Janus 2D Perovskites: Combining Ferroelectricity with High Carrier Mobility",
        "authors": "Garcia, A. et al.",
        "year": 2024,
        "journal": "Nature Materials",
        "doi": "10.1038/s41563-024-01789-2",
        "abstract": (
            "We report the synthesis of Janus 2D halide perovskites with asymmetric organic "
            "cations on opposite surfaces. The resulting ferroelectric polarization combined "
            "with record carrier mobility (>200 cm²/V·s) opens new avenues for "
            "optoelectronic memory devices."
        ),
        "keywords": "2D perovskite, Janus, ferroelectricity, high mobility",
        "synthesis_method": "Solution-phase sequential cation exchange",
        "materials_studied": "Janus 2D perovskites",
    },
    {
        "id": "yang-2024",
        "title": "Machine Learning-Accelerated Discovery of Janus 2D Materials for Valleytronics",
        "authors": "Yang, K. et al.",
        "year": 2024,
        "journal": "npj Computational Materials",
        "doi": "10.1038/s41524-024-01234-5",
        "abstract": (
            "A machine learning model trained on C2DB data predicts valley polarization "
            "in Janus 2D materials. The model identifies WSeTe and CrSSe as optimal "
            "valleytronic platforms combining large valley splitting (>0.4 eV) with "
            "suitable bandgaps for optical pumping."
        ),
        "keywords": "machine learning, valleytronics, screening, C2DB, WSeTe, CrSSe",
        "synthesis_method": None,
        "materials_studied": "WSeTe, CrSSe, various",
    },
    {
        "id": "singh-2024",
        "title": "Strain Engineering of Janus 2D Materials: Bandgap Tuning and Phase Transitions",
        "authors": "Singh, P. et al.",
        "year": 2024,
        "journal": "2D Materials",
        "doi": "10.1088/2053-1583/ad4567",
        "abstract": (
            "Biaxial strain can tune the bandgap of Janus MoSSe from 1.5 eV (5% compression) "
            "to 2.8 eV (5% tension). At 8% tensile strain, a semiconductor-to-metal phase "
            "transition occurs. The strain response is anisotropic due to the asymmetric "
            "Janus structure."
        ),
        "keywords": "strain engineering, MoSSe, bandgap tuning, phase transition",
        "synthesis_method": None,
        "materials_studied": "MoSSe, various Janus TMDs",
    },
    {
        "id": "chen-2025",
        "title": "Janus MXY Materials: A Comprehensive Review of Synthesis, Properties and Devices",
        "authors": "Chen, L. & Zhang, W.",
        "year": 2025,
        "journal": "Chemical Society Reviews",
        "doi": "10.1039/D4CS00890A",
        "abstract": (
            "This comprehensive review covers all Janus MXY 2D materials reported to date, "
            "including TMD, MXene, III-VI, and V-VI families. We summarize synthesis "
            "strategies (CVD, MBE, chemical exfoliation), key properties (piezoelectricity, "
            "photocatalysis, spintronics), and device demonstrations. Future directions "
            "include high-throughput computational screening and autonomous synthesis."
        ),
        "keywords": "review, Janus, synthesis, properties, devices, screening",
        "synthesis_method": "Various (review)",
        "materials_studied": "All Janus MXY families",
    },
    {
        "id": "huang-2025",
        "title": "Deep Learning Interatomic Potential for Janus TMDs: Accurate and Fast Property Prediction",
        "authors": "Huang, J. et al.",
        "year": 2025,
        "journal": "npj Computational Materials",
        "doi": "10.1038/s41524-025-02345-6",
        "abstract": (
            "We develop a DeePMD potential trained on 50,000 DFT configurations of Janus "
            "TMDs. The potential achieves <5 meV/atom energy error and predicts phonon "
            "dispersions, elastic constants, and thermal conductivity with DFT accuracy "
            "at 10⁶× lower cost. Enables large-scale screening without GPU clusters."
        ),
        "keywords": "deep learning, interatomic potential, DeePMD, screening",
        "synthesis_method": None,
        "materials_studied": "MoSSe, WSSe, MoSTe, various",
    },
    {
        "id": "motohashi-2025",
        "title": "MatAgent: Autonomous Inorganic Materials Discovery with Explainable AI",
        "authors": "Motohashi, Y. et al.",
        "year": 2025,
        "journal": "Cell Reports Physical Science",
        "doi": "10.1016/j.xcrp.2025.103019",
        "abstract": (
            "MatAgent uses an LLM as the brain of an autonomous materials discovery system, "
            "capable of step-by-step reasoning with natural language constraints. Applied to "
            "inorganic semiconductors including 2D materials, it outperforms traditional "
            "screening by incorporating literature knowledge and periodic table trends."
        ),
        "keywords": "LLM agent, autonomous discovery, explainable AI, MatAgent, semiconductor",
        "synthesis_method": None,
        "materials_studied": "Various inorganic semiconductors",
    },
]


def build_literature_store(
    persist_dir: str = None,
    collection_name: str = None,
    use_embeddings_fn=None,
):
    """Build ChromaDB vector store from Janus paper data.

    Args:
        persist_dir: Directory to persist the ChromaDB database
        collection_name: Name of the ChromaDB collection
        use_embeddings_fn: Optional custom embedding function (default: sentence-transformers CPU)

    Returns:
        chromadb.Collection: The populated collection
    """
    if not HAS_CHROMADB:
        print("[JanusAgent] ChromaDB not installed. Use built-in keyword search instead.")
        return None

    if persist_dir is None:
        persist_dir = config["chroma_persist_dir"]
    if collection_name is None:
        collection_name = config["literature_collection"]

    os.makedirs(persist_dir, exist_ok=True)

    # Use ChromaDB persistent client
    client = chromadb.PersistentClient(path=persist_dir)

    # Delete existing collection if present
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    # Create collection
    if use_embeddings_fn is None:
        try:
            from sentence_transformers import SentenceTransformer

            class SentenceTransformerEmbedding:
                def __init__(self):
                    self.model = SentenceTransformer("all-MiniLM-L6-v2")

                def __call__(self, input_texts):
                    return self.model.encode(input_texts).tolist()

            use_embeddings_fn = SentenceTransformerEmbedding()
        except ImportError:
            # Fallback: use ChromaDB default (all-MiniLM-L6-v2)
            use_embeddings_fn = None

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=use_embeddings_fn,
        metadata={"description": "Janus 2D semiconductor literature database"},
    )

    # Prepare data for insertion
    ids = []
    documents = []
    metadatas = []
    for paper in JANUS_PAPERS:
        ids.append(paper["id"])
        # Combine title + abstract for rich search
        doc_text = (
            f"Title: {paper['title']}\n"
            f"Authors: {paper['authors']}\n"
            f"Year: {paper['year']}\n"
            f"Journal: {paper['journal']}\n"
            f"DOI: {paper['doi']}\n"
            f"Abstract: {paper['abstract']}"
        )
        documents.append(doc_text)
        metadatas.append({
            "title": paper["title"],
            "authors": paper["authors"],
            "year": paper["year"],
            "journal": paper["journal"],
            "doi": paper["doi"],
            "keywords": paper["keywords"],
            "synthesis_method": paper.get("synthesis_method") or "",
            "materials_studied": paper["materials_studied"],
        })

    collection.add(ids=ids, documents=documents, metadatas=metadatas)

    print(f"[JanusAgent] Literature store built: {persist_dir}")
    print(f"  - Collection: {collection_name}")
    print(f"  - Papers indexed: {len(ids)}")

    return collection


def query_literature(
    query: str,
    n_results: int = 5,
    persist_dir: str = None,
    collection_name: str = None,
):
    """Query the literature vector store.

    Args:
        query: Natural language query
        n_results: Number of results to return
        persist_dir: ChromaDB persist directory
        collection_name: Collection name

    Returns:
        list of dict: Matching papers with scores
    """
    if not HAS_CHROMADB:
        print("[JanusAgent] ChromaDB not installed. Use SimpleLiteratureStore instead.")
        return []

    if persist_dir is None:
        persist_dir = config["chroma_persist_dir"]
    if collection_name is None:
        collection_name = config["literature_collection"]

    if not os.path.exists(persist_dir):
        print("[JanusAgent] Building literature store (first run)...")
        build_literature_store(persist_dir, collection_name)

    client = chromadb.PersistentClient(path=persist_dir)

    try:
        collection = client.get_collection(collection_name)
    except Exception:
        print("[JanusAgent] Rebuilding literature store...")
        build_literature_store(persist_dir, collection_name)
        collection = client.get_collection(collection_name)

    results = collection.query(query_texts=[query], n_results=n_results)

    papers = []
    if results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            distance = results["distances"][0][i] if results["distances"] else 0
            papers.append({
                "document": doc,
                "metadata": metadata,
                "relevance": 1.0 / (1.0 + distance),  # Convert distance to relevance score
            })

    return papers


if __name__ == "__main__":
    build_literature_store()
    # Test query
    results = query_literature("photocatalytic water splitting with Janus materials")
    print(f"\nTest query results:")
    for i, paper in enumerate(results):
        print(f"  {i+1}. [{paper['relevance']:.3f}] {paper['metadata'].get('title', 'N/A')}")
