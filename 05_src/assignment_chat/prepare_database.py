"""
prepare_database.py
-------------------
Run this script ONCE to build the ChromaDB vector store from the climate dataset.
Usage: python prepare_database.py

The script:
1. Downloads a curated set of climate change facts/passages
2. Chunks them into smaller units
3. Embeds them using OpenAI text-embedding-3-small
4. Persists to ./chroma_db/
"""

import os
import json
import chromadb
from chromadb.utils import embedding_functions
from dotenv import load_dotenv

load_dotenv('../.secrets')

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_GATEWAY_KEY")
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "climate_knowledge"

# --------------------------------------------------------------------------
# Climate dataset — curated passages covering key topics:
# sea level rise, extreme weather, Mekong Delta, displacement, green energy
# --------------------------------------------------------------------------
CLIMATE_PASSAGES = [
    # --- Sea Level Rise ---
    {
        "id": "slr_001",
        "text": "Global mean sea level has risen about 8–9 inches (21–24 cm) since 1880. The rate of rise is accelerating: the average rate from 2006–2015 was 3.6 mm/year, more than twice the average from 1901–1990.",
        "topic": "sea_level_rise", "region": "global"
    },
    {
        "id": "slr_002",
        "text": "Thermal expansion of warming ocean water accounts for roughly half of current sea level rise. The other half comes from melting glaciers and ice sheets in Greenland and Antarctica.",
        "topic": "sea_level_rise", "region": "global"
    },
    {
        "id": "slr_003",
        "text": "By 2100, sea levels could rise by 1–4 feet (0.3–1.2 m) under moderate emissions scenarios, and up to 8 feet (2.4 m) under high emissions, threatening coastal cities and low-lying delta regions worldwide.",
        "topic": "sea_level_rise", "region": "global"
    },
    # --- Mekong Delta ---
    {
        "id": "mekong_001",
        "text": "The Mekong Delta in southern Vietnam is one of the world's most vulnerable regions to climate change. Home to approximately 18 million people, it produces more than half of Vietnam's food supply and 90% of its rice exports.",
        "topic": "mekong_delta", "region": "vietnam"
    },
    {
        "id": "mekong_002",
        "text": "The Mekong Delta is sinking at rates of 1–2 cm per year due to groundwater extraction and sediment reduction from upstream dams, compounding the effects of sea level rise. Parts of the delta may be submerged by 2050.",
        "topic": "mekong_delta", "region": "vietnam"
    },
    {
        "id": "mekong_003",
        "text": "Saltwater intrusion in the Mekong Delta has intensified, penetrating up to 90 km inland during dry seasons. This threatens rice farming and freshwater supplies for millions of residents, driving rural-to-urban migration.",
        "topic": "mekong_delta", "region": "vietnam"
    },
    {
        "id": "mekong_004",
        "text": "Climate-induced displacement in Vietnam's Mekong Delta is a slow-onset process. Families often relocate incrementally — first sending one member to a city for work, then gradually moving entirely — rather than fleeing suddenly.",
        "topic": "mekong_delta", "region": "vietnam"
    },
    {
        "id": "mekong_005",
        "text": "Young people aged 18–25 in the Mekong Delta face compounded vulnerabilities: disrupted schooling due to floods, limited local economic opportunities, and pressure to migrate to support families, often at the cost of educational attainment.",
        "topic": "mekong_delta", "region": "vietnam"
    },
    {
        "id": "mekong_006",
        "text": "Gender inequity shapes climate adaptation in the Mekong Delta. Women and girls often have less access to financial resources, land rights, and mobility, making them more vulnerable to displacement and less able to recover from climate shocks.",
        "topic": "mekong_delta", "region": "vietnam"
    },
    # --- Climate Displacement ---
    {
        "id": "disp_001",
        "text": "The World Bank estimates that without action, climate change could force 216 million people to migrate within their own countries by 2050, with Sub-Saharan Africa, South Asia, and Southeast Asia most affected.",
        "topic": "displacement", "region": "global"
    },
    {
        "id": "disp_002",
        "text": "Slow-onset climate events — including sea level rise, desertification, and salinization — are distinct from sudden disasters. They erode livelihoods gradually, making it harder to identify a clear moment of displacement.",
        "topic": "displacement", "region": "global"
    },
    {
        "id": "disp_003",
        "text": "Climate migrants often face a 'triple burden': loss of home and livelihood, lack of legal recognition as climate refugees under international law, and social stigma in destination cities.",
        "topic": "displacement", "region": "global"
    },
    # --- Extreme Weather ---
    {
        "id": "weather_001",
        "text": "Climate change is intensifying extreme weather events. Heatwaves are becoming more frequent and severe; the likelihood of a 1-in-50-year heat event has already doubled due to human-caused warming.",
        "topic": "extreme_weather", "region": "global"
    },
    {
        "id": "weather_002",
        "text": "Tropical cyclones (hurricanes and typhoons) are becoming more intense as ocean temperatures rise. While total storm frequency may not increase, the proportion of storms reaching Category 4 or 5 intensity is rising.",
        "topic": "extreme_weather", "region": "global"
    },
    {
        "id": "weather_003",
        "text": "Vietnam is among the world's most disaster-prone countries, regularly impacted by typhoons, flooding, and drought. The country experiences an average of 6–8 typhoons per year, with climate change increasing their intensity.",
        "topic": "extreme_weather", "region": "vietnam"
    },
    # --- Temperature & Emissions ---
    {
        "id": "temp_001",
        "text": "Global average temperature has already risen approximately 1.1–1.2°C above pre-industrial levels. The Paris Agreement aims to limit warming to 1.5°C, but current policies put the world on track for 2.5–3°C of warming by 2100.",
        "topic": "temperature", "region": "global"
    },
    {
        "id": "temp_002",
        "text": "Carbon dioxide (CO2) concentrations in the atmosphere have exceeded 420 parts per million (ppm) — the highest level in over 3 million years. Fossil fuel combustion and deforestation are the primary drivers.",
        "topic": "emissions", "region": "global"
    },
    {
        "id": "temp_003",
        "text": "Methane (CH4) is a potent greenhouse gas, approximately 80 times more powerful than CO2 over a 20-year period. Agriculture, livestock, and fossil fuel extraction are major methane sources.",
        "topic": "emissions", "region": "global"
    },
    # --- Biodiversity ---
    {
        "id": "bio_001",
        "text": "Climate change is the third leading driver of biodiversity loss. Up to 1 million species face extinction risk, and ecosystems like coral reefs, Arctic tundra, and tropical forests are undergoing rapid transformation.",
        "topic": "biodiversity", "region": "global"
    },
    {
        "id": "bio_002",
        "text": "Coral reefs cover less than 1% of the ocean floor but support 25% of all marine species. At 1.5°C of warming, 70–90% of coral reefs are projected to decline; at 2°C, more than 99% would be lost.",
        "topic": "biodiversity", "region": "global"
    },
    # --- Green Energy & Solutions ---
    {
        "id": "energy_001",
        "text": "Renewable energy capacity is growing rapidly. Solar and wind power together accounted for 90% of new electricity capacity added globally in 2023, with costs falling by over 90% for solar and 70% for wind since 2010.",
        "topic": "green_energy", "region": "global"
    },
    {
        "id": "energy_002",
        "text": "Vietnam has become one of Southeast Asia's leading solar energy markets, with installed solar capacity growing from near-zero in 2017 to over 16 GW by 2022, driven by feed-in tariffs and falling panel costs.",
        "topic": "green_energy", "region": "vietnam"
    },
    {
        "id": "energy_003",
        "text": "The green energy transition creates new jobs but also displaces workers in fossil fuel industries. 'Just transition' policies aim to ensure affected workers and communities receive support, training, and economic alternatives.",
        "topic": "green_energy", "region": "global"
    },
    # --- Climate Policy ---
    {
        "id": "policy_001",
        "text": "The Paris Agreement, adopted in 2015 by 196 parties, set the goal of limiting global warming to well below 2°C above pre-industrial levels, with efforts to limit warming to 1.5°C. Countries submit Nationally Determined Contributions (NDCs) outlining their climate actions.",
        "topic": "policy", "region": "global"
    },
    {
        "id": "policy_002",
        "text": "Loss and Damage — the irreversible harm caused by climate change that cannot be adapted to — became a major issue at COP27 in 2022, when a dedicated fund was established to help vulnerable nations cope with climate impacts they did not cause.",
        "topic": "policy", "region": "global"
    },
    {
        "id": "policy_003",
        "text": "Vietnam has pledged to achieve net-zero carbon emissions by 2050 and has committed to ending coal power by 2040. The country's Power Development Plan 8 prioritizes offshore wind and solar expansion.",
        "topic": "policy", "region": "vietnam"
    },
    # --- Climate & Education ---
    {
        "id": "edu_001",
        "text": "Climate change threatens educational outcomes globally. Extreme heat reduces school attendance and cognitive performance; floods destroy school infrastructure; and displacement forces children to drop out to support families or because schools are inaccessible.",
        "topic": "education", "region": "global"
    },
    {
        "id": "edu_002",
        "text": "UNESCO estimates that 40 million children lose schooling each year due to climate-related disasters. Girls are disproportionately affected, as they are more likely to be kept home to support domestic recovery efforts after disasters.",
        "topic": "education", "region": "global"
    },
    {
        "id": "edu_003",
        "text": "Sen's Capability Approach, applied to climate and education, argues that climate change constrains the real freedoms and opportunities of young people — reducing their capabilities to pursue education, livelihoods, and meaningful lives.",
        "topic": "education", "region": "global"
    },
    # --- Climate Adaptation ---
    {
        "id": "adapt_001",
        "text": "Climate adaptation refers to adjustments in natural or human systems in response to actual or expected climate change. Examples include building sea walls, shifting crop varieties, restoring mangroves, and developing early warning systems.",
        "topic": "adaptation", "region": "global"
    },
    {
        "id": "adapt_002",
        "text": "Mangrove forests serve as natural buffers against coastal erosion, storm surges, and saltwater intrusion. Vietnam has lost over 50% of its mangrove cover since 1943, and restoration programs are now a key climate adaptation strategy in the Mekong Delta.",
        "topic": "adaptation", "region": "vietnam"
    },
    {
        "id": "adapt_003",
        "text": "Floating rice varieties and saline-tolerant crops are being introduced in the Mekong Delta to help farmers adapt to saltwater intrusion. These agricultural adaptations allow farming to continue in areas that would otherwise become unproductive.",
        "topic": "adaptation", "region": "vietnam"
    },
]


def build_database():
    print(f"Building ChromaDB at: {CHROMA_PATH}")
    print(f"Number of passages: {len(CLIMATE_PASSAGES)}")

    # Initialize ChromaDB with file persistence
    client = chromadb.PersistentClient(path=CHROMA_PATH)

    # Use OpenAI embeddings
    openai_ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    # Delete existing collection if rebuilding
    try:
        client.delete_collection(COLLECTION_NAME)
        print(f"Deleted existing collection: {COLLECTION_NAME}")
    except Exception:
        pass

    # Create collection
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=openai_ef,
        metadata={"hnsw:space": "cosine"}
    )

    # Prepare data
    ids = [p["id"] for p in CLIMATE_PASSAGES]
    texts = [p["text"] for p in CLIMATE_PASSAGES]
    metadatas = [{"topic": p["topic"], "region": p["region"]} for p in CLIMATE_PASSAGES]

    # Add to collection in batches
    batch_size = 10
    for i in range(0, len(texts), batch_size):
        batch_ids = ids[i:i+batch_size]
        batch_texts = texts[i:i+batch_size]
        batch_meta = metadatas[i:i+batch_size]
        collection.add(documents=batch_texts, ids=batch_ids, metadatas=batch_meta)
        print(f"  Added batch {i//batch_size + 1}: {len(batch_ids)} passages")

    print(f"\n✅ Done! Collection '{COLLECTION_NAME}' has {collection.count()} documents.")
    print(f"   Saved to: {CHROMA_PATH}")


if __name__ == "__main__":
    build_database()
