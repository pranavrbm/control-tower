"""RAG ingestion pipeline for supply chain news events.

This module handles generating synthetic news data, ingesting news into ChromaDB
with sentence-transformer embeddings, and building a BM25 index for hybrid retrieval.
"""

from __future__ import annotations

import csv
import logging
import pickle
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, cast
from uuid import UUID, uuid4

import chromadb
import torch
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from control_tower.core.config import DATA_PROCESSED_DIR
from control_tower.schemas import NewsEvent, NewsEventSeverity, NewsEventType

log = logging.getLogger(__name__)

# Configuration constants
NEWS_CSV_PATH: Final[Path] = DATA_PROCESSED_DIR / "news.csv"
CHROMA_DB_PATH: Final[Path] = DATA_PROCESSED_DIR / "chroma_db"
BM25_INDEX_PATH: Final[Path] = DATA_PROCESSED_DIR / "bm25_index.pkl"
EMBEDDING_MODEL_NAME: Final[str] = "all-MiniLM-L6-v2"
CHROMA_COLLECTION_NAME: Final[str] = "supply_chain_news"
DEFAULT_NEWS_COUNT: Final[int] = 50

# Synthetic news dataset covering electronic component distribution disruptions
SYNTHETIC_NEWS: Final[list[dict[str, Any]]] = [
    {
        "title": "Shanghai Port Closure Halts Semiconductor Exports",
        "summary": "China's Shanghai port suspended operations due to COVID-19 lockdowns, causing massive backlogs in semiconductor and electronic component shipments. Major foundries report 3-4 week delays for wafer shipments to global customers.",
        "event_type": NewsEventType.PORT_CONGESTION,
        "severity": NewsEventSeverity.CRITICAL,
        "affected_countries": ["China"],
        "affected_regions": ["East Asia", "Shanghai"],
        "affected_ports": ["Shanghai", "Yangshan"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/1",
    },
    {
        "title": "Taiwan Imposes Export Restrictions on Advanced Chips",
        "summary": "Taiwan's Ministry of Economic Affairs announced new export controls on 3nm and 5nm semiconductor technologies, requiring licenses for shipments to certain countries. TSMC and UMC warn of potential supply disruptions for AI accelerator chips.",
        "event_type": NewsEventType.GEOPOLITICAL,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Taiwan"],
        "affected_regions": ["East Asia", "Hsinchu"],
        "affected_ports": ["Taichung", "Kaohsiung"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/2",
    },
    {
        "title": "Typhoon Haikui Batters Southeast Asia Manufacturing Hubs",
        "summary": "Super Typhoon Haikui made landfall across Vietnam and Thailand, flooding industrial parks in Bac Ninh and Chonburi. Major EMS providers including Foxconn and Pegatron report production stoppages affecting smartphone and laptop assembly lines.",
        "event_type": NewsEventType.WEATHER,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Vietnam", "Thailand"],
        "affected_regions": ["Southeast Asia", "Bac Ninh", "Chonburi"],
        "affected_ports": ["Hai Phong", "Laem Chabang"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/3",
    },
    {
        "title": "Suez Canal Transit Delays Impact Europe-Asia Electronics Trade",
        "summary": "Ongoing Houthi attacks in the Red Sea force major carriers to reroute around Cape of Good Hope, adding 14-21 days to transit times. Electronic component shipments from Malaysia and Singapore to European distributors face significant delays and surcharges.",
        "event_type": NewsEventType.TRANSPORTATION,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Egypt", "Malaysia", "Singapore"],
        "affected_regions": ["Middle East", "Southeast Asia", "Europe"],
        "affected_ports": ["Suez", "Port Said", "Singapore", "Port Klang"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/4",
    },
    {
        "title": "Dresden Fab Power Outage Disrupts European Auto Chip Supply",
        "summary": "A major power outage at GlobalFoundries' Dresden fab halted production of 28nm and 40nm automotive MCUs. European automakers warn of potential line stoppages within 2-3 weeks as safety stock depletes.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Germany"],
        "affected_regions": ["Europe", "Saxony"],
        "affected_ports": ["Hamburg", "Rotterdam"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/5",
    },
    {
        "title": "North American Rail Strike Threatens Component Distribution",
        "summary": "Major US freight railroads (Union Pacific, BNSF) face potential strike action over labor disputes. Electronic component distributors in Dallas, Chicago, and Atlanta warn of imminent delivery failures for passive components and connectors.",
        "event_type": NewsEventType.TRANSPORTATION,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["USA"],
        "affected_regions": ["North America", "Texas", "Illinois", "Georgia"],
        "affected_ports": ["Los Angeles", "Long Beach", "Houston"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/6",
    },
    {
        "title": "Malaysia Penang Floods Submerge Semiconductor Assembly Plants",
        "summary": "Severe monsoon flooding in Penang damaged facilities for ASE, Unisem, and other OSAT providers. Packaging and test operations for power management ICs and RF components expected offline for 4-6 weeks.",
        "event_type": NewsEventType.WEATHER,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Malaysia"],
        "affected_regions": ["Southeast Asia", "Penang"],
        "affected_ports": ["Penang", "Port Klang"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/7",
    },
    {
        "title": "Japan Restricts Photoresist Exports to China",
        "summary": "Japan's METI tightened export controls on high-purity photoresists and other semiconductor materials to China, citing national security. Chinese chipmakers scramble to qualify alternative sources from South Korea and domestic suppliers.",
        "event_type": NewsEventType.GEOPOLITICAL,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Japan", "China"],
        "affected_regions": ["East Asia"],
        "affected_ports": ["Tokyo", "Yokohama", "Shanghai"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/8",
    },
    {
        "title": "South Korea Truckers Strike Disrupts Chip Logistics",
        "summary": "Nationwide trucker strike in South Korea paralyzed logistics for Samsung Electronics and SK Hynix fabs in Gyeonggi and North Chungcheong. Wafer shipments to OSAT providers in China and Southeast Asia delayed by 7-10 days.",
        "event_type": NewsEventType.TRANSPORTATION,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["South Korea"],
        "affected_regions": ["East Asia", "Gyeonggi", "North Chungcheong"],
        "affected_ports": ["Busan", "Incheon"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/9",
    },
    {
        "title": "Texas Winter Storm Freezes Analog Semiconductor Production",
        "summary": "Severe winter storm caused power outages at TI's Sherman and Richardson fabs, and NXP's Austin facility. Analog and power management IC production halted, affecting automotive and industrial supply chains globally.",
        "event_type": NewsEventType.WEATHER,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["USA"],
        "affected_regions": ["North America", "Texas"],
        "affected_ports": ["Houston", "Dallas"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/10",
    },
    {
        "title": "India Semiconductor Mission Accelerates Domestic Production",
        "summary": "India's government approved $15B in incentives for semiconductor manufacturing, with Tata Electronics and CG Power breaking ground on fabs in Gujarat and Assam. Expected to ease global dependency on East Asia by 2027-2028.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["India"],
        "affected_regions": ["South Asia", "Gujarat", "Assam"],
        "affected_ports": ["Mundra", "Kolkata"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/11",
    },
    {
        "title": "Vietnam Emerges as Alternative Assembly Hub Amid China Diversification",
        "summary": "Major electronics brands accelerate Vietnam assembly capacity with $8B new investments. Samsung, LG, and Foxconn expanding in Bac Giang and Hai Duong provinces, reducing China exposure for smartphone and wearable production.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["Vietnam"],
        "affected_regions": ["Southeast Asia", "Bac Giang", "Hai Duong"],
        "affected_ports": ["Hai Phong", "Cai Mep"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/12",
    },
    {
        "title": "Rare Earth Export Quotas Tighten from China",
        "summary": "China's Ministry of Commerce reduced export quotas for heavy rare earths (dysprosium, terbium) by 20% for H2 2024. Affects production of permanent magnets for EV motors, wind turbines, and HDD actuators.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["China"],
        "affected_regions": ["East Asia", "Inner Mongolia", "Jiangxi"],
        "affected_ports": ["Baotou", "Ganzhou"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/13",
    },
    {
        "title": "Panama Canal Drought Reduces Container Capacity 36%",
        "summary": "Historic low water levels force Panama Canal Authority to cut daily transits from 36 to 22. Electronics shipments from Asia to US East Coast face 2-3 week delays and $2,000+ per container surcharges.",
        "event_type": NewsEventType.TRANSPORTATION,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Panama"],
        "affected_regions": ["Central America", "Global Trade Routes"],
        "affected_ports": ["Balboa", "Cristobal", "Los Angeles", "New York"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/14",
    },
    {
        "title": "Intel Foundry Services Delays 18A Process to 2025",
        "summary": "Intel announced its 18A (1.8nm) process node will slip to mid-2025, impacting fabless customers planning advanced AI chip tape-outs. TSMC 3nm capacity remains fully booked through 2024.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["USA"],
        "affected_regions": ["North America", "Arizona", "Oregon"],
        "affected_ports": [],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/15",
    },
    {
        "title": "Earthquake in Hualien Disrupts Taiwan Advanced Packaging",
        "summary": "Magnitude 7.2 earthquake struck Hualien, causing temporary evacuations at ASE's Chungli and Kaohsiung advanced packaging facilities. CoWoS and InFO capacity for HBM and AI accelerators may face 1-2 week recovery.",
        "event_type": NewsEventType.WEATHER,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Taiwan"],
        "affected_regions": ["East Asia", "Hualien", "Taoyuan", "Kaohsiung"],
        "affected_ports": ["Taichung", "Kaohsiung"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/16",
    },
    {
        "title": "EU Chips Act Funding Approved for European Fabs",
        "summary": "European Commission approved €43B Chips Act funding for STMicroelectronics, Infineon, and GlobalFoundries expansion in France, Germany, and Italy. Targets 20% global semiconductor production share by 2030.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["France", "Germany", "Italy"],
        "affected_regions": ["Europe", "Crolles", "Dresden", "Catania"],
        "affected_ports": ["Marseille", "Hamburg", "Rotterdam", "Gioia Tauro"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/17",
    },
    {
        "title": "Hurricane Beryl Threatens Gulf Coast Chemical Plants",
        "summary": "Category 4 Hurricane Beryl tracking toward Texas Gulf Coast threatens Dow, BASF, and LyondellBasell facilities producing specialty chemicals for semiconductor manufacturing. Potential ethylene and propylene supply disruptions.",
        "event_type": NewsEventType.WEATHER,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["USA"],
        "affected_regions": ["North America", "Texas Gulf Coast"],
        "affected_ports": ["Houston", "Corpus Christi", "Beaumont"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/18",
    },
    {
        "title": "China Anti-Dumping Probe on US/EU/Japan Polyimide",
        "summary": "China's MOFCOM launched anti-dumping investigation on polyimide imports from US, EU, Japan, and Taiwan. Polyimide critical for flexible PCBs and chip packaging; potential 20-30% tariffs could raise flexible electronics costs.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["China", "USA", "Japan", "Taiwan"],
        "affected_regions": ["East Asia", "North America", "Europe"],
        "affected_ports": ["Shanghai", "Tokyo", "Los Angeles", "Rotterdam"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/19",
    },
    {
        "title": "Micron Hiroshima Fab Expansion On Track for 2025",
        "summary": "Micron Technology confirmed $3.6B Hiroshima fab expansion for 1-gamma DRAM remains on schedule. Japanese government subsidies cover 50% of investment. Will add 200K wafers/month capacity for AI server memory.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["Japan"],
        "affected_regions": ["East Asia", "Hiroshima"],
        "affected_ports": ["Hiroshima", "Kobe"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/20",
    },
    {
        "title": "Red Sea Crisis Extends Cape Route Transit to 35 Days",
        "summary": "Continued Houthi attacks extend Asia-Europe transit via Cape of Good Hope to 35 days average. Maersk and MSC implement peak season surcharges of $3,500/FEU. Air freight rates for electronics surge 40% YoY.",
        "event_type": NewsEventType.TRANSPORTATION,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Egypt", "Yemen"],
        "affected_regions": ["Middle East", "Global Trade Routes"],
        "affected_ports": ["Suez", "Jebel Ali", "Singapore", "Rotterdam", "Antwerp"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/21",
    },
    {
        "title": "SK Hynix Mass Production of HBM3E Begins",
        "summary": "SK Hynix started mass production of 12-layer HBM3E for NVIDIA Blackwell GPUs. Supply allocated to major AI customers through 2025. Competing with Samsung and Micron for limited advanced packaging capacity.",
        "event_type": NewsEventType.DEMAND_SPIKE,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["South Korea"],
        "affected_regions": ["East Asia", "Icheon", "Cheongju"],
        "affected_ports": ["Incheon", "Busan"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/22",
    },
    {
        "title": "US CHIPS Act Funding Awards for Arizona Fabs",
        "summary": "Commerce Department finalized $8.5B direct funding and $11B loans for TSMC Arizona fabs (4nm, 3nm, 2nm). First 4nm production begins 2025, reducing US reliance on Taiwan for leading-edge logic.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["USA"],
        "affected_regions": ["North America", "Arizona"],
        "affected_ports": ["Los Angeles", "Long Beach"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/23",
    },
    {
        "title": "Drought in Sichuan Cuts Hydropower for Silicon Production",
        "summary": "Severe drought in Sichuan province reduces hydropower generation by 40%, forcing power rationing for ferrosilicon and polysilicon smelters. Solar wafer and semiconductor-grade silicon prices surge 25% in spot market.",
        "event_type": NewsEventType.WEATHER,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["China"],
        "affected_regions": ["East Asia", "Sichuan", "Yunnan"],
        "affected_ports": ["Chongqing", "Shanghai"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/24",
    },
    {
        "title": "Philippines Typhoon Season Disrupts Automotive Electronics",
        "summary": "Active typhoon season (Typhoons Yagi, Bebinca) floods industrial zones in Calamba and Laguna. Automotive ECU and sensor assembly lines for Japanese OEMs face 2-3 week recovery. Manila port congestion adds shipping delays.",
        "event_type": NewsEventType.WEATHER,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Philippines"],
        "affected_regions": ["Southeast Asia", "Calabarzon"],
        "affected_ports": ["Manila", "Subic", "Batangas"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/25",
    },
    {
        "title": "Mexico Nearshoring Boom Strains Border Logistics",
        "summary": "Record $36B electronics manufacturing investment in Mexico (Queretaro, Tijuana, Monterrey) overwhelms US-Mexico border crossings. Wait times exceed 8 hours at Laredo and Otay Mesa, causing JIT delivery failures for auto electronics.",
        "event_type": NewsEventType.TRANSPORTATION,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Mexico", "USA"],
        "affected_regions": ["North America", "Bajio", "Border Region"],
        "affected_ports": ["Manzanillo", "Lazaro Cardenas", "Laredo", "El Paso"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/26",
    },
    {
        "title": "ASML EUV Lithography Tool Delays Impact 3nm Ramp",
        "summary": "ASML reports 6-month delay in NXE:3800E EUV scanner deliveries due to supplier quality issues. TSMC, Samsung, and Intel 3nm/2nm ramp schedules at risk. Limited alternative: older NXE:3600D tools at capacity.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Netherlands"],
        "affected_regions": ["Europe", "Veldhoven"],
        "affected_ports": ["Rotterdam", "Amsterdam"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/27",
    },
    {
        "title": "Global Foundry Utilization Hits 95% Amid AI Demand",
        "summary": "TrendForce reports global foundry utilization reached 95% in Q3 2024 driven by AI accelerator demand. Mature nodes (28nm, 40nm, 65nm) fully booked through Q1 2025. Automotive and industrial customers face allocation cuts.",
        "event_type": NewsEventType.DEMAND_SPIKE,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Taiwan", "South Korea", "China", "USA", "Germany", "Singapore"],
        "affected_regions": ["Global"],
        "affected_ports": [],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/28",
    },
    {
        "title": "Indonesia Bans Raw Nickel Ore Exports to Boost Domestic Processing",
        "summary": "Indonesia extended ban on raw nickel ore exports, requiring domestic smelting. Affects stainless steel and battery-grade nickel sulfate supply for EV batteries. Chinese smelters in Sulawesi ramp up HPAL capacity.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Indonesia"],
        "affected_regions": ["Southeast Asia", "Sulawesi", "Morowali"],
        "affected_ports": ["Makassar", "Kendari"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/29",
    },
    {
        "title": "Cyberattack on Major Logistics Provider Disrupts Tracking",
        "summary": "Ransomware attack on major 3PL provider (DB Schenker / Kuehne+Nagel) disabled shipment tracking and warehouse management systems for 72 hours. Electronic component distributors unable to locate in-transit inventory.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Germany", "Global"],
        "affected_regions": ["Global"],
        "affected_ports": ["Hamburg", "Rotterdam", "Singapore", "Los Angeles"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/30",
    },
    {
        "title": "Japan Restricts 23 Chip Materials Exports to China",
        "summary": "Japan expanded export controls to 23 semiconductor materials including high-purity hydrogen fluoride, photoresists, and fluorinated polyimides. Aligned with US Oct 2023 rules. Chinese fabs accelerate domestic material qualification.",
        "event_type": NewsEventType.GEOPOLITICAL,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Japan", "China"],
        "affected_regions": ["East Asia"],
        "affected_ports": ["Tokyo", "Yokohama", "Shanghai", "Ningbo"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/31",
    },
    {
        "title": "Vietnam Port Congestion at Cai Mep Adds 2 Week Delay",
        "summary": "Cai Mep-Thi Vai port complex faces severe congestion with 15+ vessels at anchor. Electronics exports from Samsung, Foxconn, and Luxshare facilities delayed. Shippers divert to Hai Phong adding inland transport costs.",
        "event_type": NewsEventType.PORT_CONGESTION,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Vietnam"],
        "affected_regions": ["Southeast Asia", "Ba Ria-Vung Tau"],
        "affected_ports": ["Cai Mep", "Hai Phong"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/32",
    },
    {
        "title": "European Gas Price Spike Threatens Polysilicon Production",
        "summary": "Dutch TTF gas prices surge to €45/MWh on Russian supply concerns. Wacker Chemie and Hemlock Semiconductor warn of potential polysilicon production cuts in Germany and US. Solar and semiconductor wafer costs may rise 15-20%.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Germany", "USA"],
        "affected_regions": ["Europe", "North America", "Bavaria", "Michigan"],
        "affected_ports": ["Hamburg", "Detroit"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/33",
    },
    {
        "title": "Malaysia Implements Targeted Diesel Subsidy Rationalization",
        "summary": "Malaysia's targeted diesel subsidy removal increases logistics costs for semiconductor supply chain by 15-20%. Trucking rates from Penang/Kulim to Port Klang and Singapore rise. OSAT providers evaluate cost pass-through to customers.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["Malaysia"],
        "affected_regions": ["Southeast Asia", "Penang", "Kulim", "Kedah"],
        "affected_ports": ["Penang", "Port Klang"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/34",
    },
    {
        "title": "Taiwan Water Shortage Threatens Chip Fab Operations",
        "summary": "TSMC and UMC activate water conservation measures as reservoir levels drop below 20% in Hsinchu and Taichung. Trucked-in industrial water adds cost. 2021 drought precedent caused minor production adjustments.",
        "event_type": NewsEventType.WEATHER,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Taiwan"],
        "affected_regions": ["East Asia", "Hsinchu", "Taichung", "Tainan"],
        "affected_ports": ["Taichung", "Kaohsiung"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/35",
    },
    {
        "title": "US Expands Entity List to 42 Chinese Semiconductor Firms",
        "summary": "BIS added 42 Chinese entities to Entity List including Yangtze Memory (YMTC), CXMT, and SMEE subsidiaries. Restricts access to US-origin EDA tools, manufacturing equipment, and advanced process technology.",
        "event_type": NewsEventType.GEOPOLITICAL,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["USA", "China"],
        "affected_regions": ["East Asia", "North America"],
        "affected_ports": [],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/36",
    },
    {
        "title": "India-Taiwan Semiconductor Partnership Announced",
        "summary": "India and Taiwan signed MoU for semiconductor supply chain cooperation. TSMC, UMC, and MediaTek to explore Indian packaging/test facilities. Foxconn and Tata Electronics joint venture advances in Gujarat.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["India", "Taiwan"],
        "affected_regions": ["South Asia", "East Asia", "Gujarat", "Hsinchu"],
        "affected_ports": ["Mundra", "Taichung"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/37",
    },
    {
        "title": "Hurricane Season 2024: Gulf Coast Petrochemical Risk Elevated",
        "summary": "NOAA predicts 85% chance of above-normal Atlantic hurricane season. Gulf Coast cracker plants (ethylene, propylene) face shutdown risk. Semiconductor specialty chemicals (photoresist solvents, developers) supply vulnerable.",
        "event_type": NewsEventType.WEATHER,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["USA"],
        "affected_regions": ["North America", "Gulf Coast", "Texas", "Louisiana"],
        "affected_ports": ["Houston", "Corpus Christi", "New Orleans", "Beaumont"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/38",
    },
    {
        "title": "CXL Memory Standard Adoption Accelerates in Data Centers",
        "summary": "CXL 2.0/3.0 adoption drives new demand for DDR5 memory controllers and retimers. Astera Labs, Renesas, and Montage Technology ramp production. Creates additional demand for mature-node foundry capacity (28nm/40nm).",
        "event_type": NewsEventType.DEMAND_SPIKE,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["USA", "Taiwan", "China"],
        "affected_regions": ["North America", "East Asia"],
        "affected_ports": [],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/39",
    },
    {
        "title": "China Gallium/Germanium Export Controls Take Effect",
        "summary": "China's export licensing requirements for gallium and germanium products now in force. Critical for GaAs RF chips, GaN power devices, and Ge substrates. Western buyers face 60-90 day license approval delays.",
        "event_type": NewsEventType.GEOPOLITICAL,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["China"],
        "affected_regions": ["East Asia", "Global Supply Chain"],
        "affected_ports": ["Shanghai", "Beijing"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/40",
    },
    {
        "title": "African Port Infrastructure Investment Reduces Transit Times",
        "summary": "DP World and APM Terminals invest $2B in Mombasa, Dar es Salaam, and Lagos port modernization. Reduces East Africa electronics import transit by 30%. Kenya and Nigeria emerge as regional distribution hubs.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["Kenya", "Tanzania", "Nigeria"],
        "affected_regions": ["Africa", "East Africa", "West Africa"],
        "affected_ports": ["Mombasa", "Dar es Salaam", "Lagos", "Apapa"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/41",
    },
    {
        "title": "South Korea K-Chips Act Tax Credits Boost Domestic Investment",
        "summary": "Korea's K-Chips Act provides 15-25% tax credits for semiconductor facility investment. Samsung, SK Hynix, and DB HiTek announce $47B combined investment through 2027. Strengthens Korea's foundry and memory position.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["South Korea"],
        "affected_regions": ["East Asia", "Gyeonggi", "Chungcheong"],
        "affected_ports": ["Pyeongtaek", "Cheongju", "Busan"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/42",
    },
    {
        "title": "Container Spot Rates Asia-US West Coast Surge 200%",
        "summary": "Drewry World Container Index shows Shanghai-Los Angeles spot rates hit $6,500/FEU (vs $2,200 Jan 2024). Peak season surcharges + Red Sea diversion + port congestion create perfect storm for electronics shippers.",
        "event_type": NewsEventType.TRANSPORTATION,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["China", "USA"],
        "affected_regions": ["East Asia", "North America", "Transpacific"],
        "affected_ports": ["Shanghai", "Ningbo", "Los Angeles", "Long Beach", "Oakland"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/43",
    },
    {
        "title": "Intel Ohio Fab Groundbreaking Delayed to 2025",
        "summary": "Intel's $28B Ohio mega-fab project groundbreaking pushed to 2025 due to CHIPS Act funding negotiation delays and market conditions. First 18A/14A production now targeted 2027-2028. Impacts US leading-edge foundry roadmap.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["USA"],
        "affected_regions": ["North America", "Ohio"],
        "affected_ports": [],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/44",
    },
    {
        "title": "Renesas Acquires Altium for PCB Design Integration",
        "summary": "Renesas Electronics completes $5.9B acquisition of Altium, integrating PCB design software with MCU/MPU portfolio. Enables co-optimization of hardware/software for automotive and industrial customers. Minor supply chain impact.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["Japan", "Australia"],
        "affected_regions": ["East Asia", "Oceania"],
        "affected_ports": [],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/45",
    },
    {
        "title": "Global Semiconductor Inventory Normalizes to 4.2 Months",
        "summary": "SIA reports global semiconductor inventory normalized to 4.2 months supply (vs 5.8 months peak 2023). Memory inventory below 3 months. Analog, power, and discrete remain tight at 4.5-5 months. Demand recovery uneven by segment.",
        "event_type": NewsEventType.DEMAND_SPIKE,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["Global"],
        "affected_regions": ["Global"],
        "affected_ports": [],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/46",
    },
    {
        "title": "European Customs Delays for Dual-Use Electronics Components",
        "summary": "EU Regulation 2021/821 enforcement tightens dual-use export controls. Customs holds at Frankfurt, Amsterdam, and Paris add 5-15 days for FPGAs, high-speed ADCs, and RF components. Distributors require end-use certificates.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Germany", "Netherlands", "France"],
        "affected_regions": ["Europe"],
        "affected_ports": ["Frankfurt", "Amsterdam", "Paris", "Rotterdam"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/47",
    },
    {
        "title": "Subsea Cable Cuts Disrupt Asia-Europe Financial/Trade Data",
        "summary": "Multiple subsea cable cuts in Red Sea (Seacom, TGN, AAE-1) degrade internet connectivity between Asia and Europe. High-frequency trading and real-time supply chain visibility platforms experience latency spikes and outages.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Egypt", "Yemen", "Global"],
        "affected_regions": ["Middle East", "Global Digital Infrastructure"],
        "affected_ports": [],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/48",
    },
    {
        "title": "Mexico Electricity Reform Threatens Manufacturing Power Supply",
        "summary": "Mexico's CFE electricity reform prioritizes state utility over private renewables. Industrial parks in Queretaro, San Luis Potosi, and Nuevo Leon face power reliability risks. Electronics manufacturers evaluate backup generation investment.",
        "event_type": NewsEventType.REGULATORY,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Mexico"],
        "affected_regions": ["North America", "Bajio", "Northeast Mexico"],
        "affected_ports": ["Manzanillo", "Altamira"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/49",
    },
    {
        "title": "AI Server Demand Drives 40% PCB Price Increase",
        "summary": "High-layer count PCBs for AI servers (20+ layers, HDI, low-loss materials) face 40% price surge. Shengyi, ITEQ, and Panasonic laminate allocations tight. PCB fabricators in Taiwan, China, and Korea at full capacity through 2024.",
        "event_type": NewsEventType.DEMAND_SPIKE,
        "severity": NewsEventSeverity.HIGH,
        "affected_countries": ["Taiwan", "China", "South Korea"],
        "affected_regions": ["East Asia"],
        "affected_ports": ["Taichung", "Kaohsiung", "Shanghai", "Incheon"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/50",
    },
    {
        "title": "Greenland Rare Earth Project Advances to Feasibility",
        "summary": "Energy Transition Minerals' Kvanefjeld project in Greenland completes PFS for heavy rare earths (dysprosium, terbium). Could provide 10% global supply outside China by 2028. Environmental permitting remains key risk.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["Greenland", "Denmark"],
        "affected_regions": ["Arctic", "Europe"],
        "affected_ports": ["Nuuk"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/51",
    },
    {
        "title": "TSMC CoWoS Capacity Expansion on Track for 2025",
        "summary": "TSMC confirms CoWoS advanced packaging capacity doubling by end-2025. New facilities in Miaoli and Taichung. NVIDIA, AMD, and Broadcom AI accelerator demand drives 100% utilization. Limited spot capacity for smaller customers.",
        "event_type": NewsEventType.SUPPLIER_ISSUE,
        "severity": NewsEventSeverity.MEDIUM,
        "affected_countries": ["Taiwan"],
        "affected_regions": ["East Asia", "Miaoli", "Taichung"],
        "affected_ports": ["Taichung", "Kaohsiung"],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/52",
    },
    {
        "title": "Global Foundry Capex Hits Record $150B in 2024",
        "summary": "SEMI reports global semiconductor equipment billings reached $150B in 2024. TSMC, Samsung, Intel, and SMIC lead spending. Memory capex moderates while logic/foundry accelerates for AI. Equipment lead times extend to 18-24 months.",
        "event_type": NewsEventType.DEMAND_SPIKE,
        "severity": NewsEventSeverity.LOW,
        "affected_countries": ["Global"],
        "affected_regions": ["Global"],
        "affected_ports": [],
        "source_name": "Simulated scenario library",
        "source_url": "simulated://scenario/53",
    },
]


def get_device() -> str:
    """Auto-detect GPU availability for embeddings."""
    return "cuda" if torch.cuda.is_available() else "cpu"


def generate_synthetic_news(count: int = DEFAULT_NEWS_COUNT) -> list[NewsEvent]:
    """Generate synthetic supply chain disruption news events.

    Args:
        count: Number of news events to generate (max 53).

    Returns:
        List of NewsEvent objects with synthetic data.
    """
    log.info("Generating %d synthetic news events", count)
    events = []

    # Use the predefined synthetic news, cycling if more requested
    for i in range(min(count, len(SYNTHETIC_NEWS))):
        news_item = SYNTHETIC_NEWS[i]
        # Spread dates over the last 6 months
        base_time = datetime.now(UTC)
        published_at = base_time - timedelta(days=(i * 3) % 180)

        event = NewsEvent(
            event_id=uuid4(),
            title=news_item["title"],
            summary=news_item["summary"],
            event_type=news_item["event_type"],
            severity=news_item["severity"],
            affected_countries=news_item["affected_countries"],
            affected_regions=news_item["affected_regions"],
            affected_ports=news_item["affected_ports"],
            published_at=published_at,
            source_url=news_item.get("source_url", f"simulated://scenario/{i + 1}"),
            source_name=news_item["source_name"],
            relevance_score=1.0,  # Synthetic data is fully relevant
            extracted_at=base_time,
        )
        events.append(event)

    log.info("Generated %d synthetic news events", len(events))
    return events


def save_news_to_csv(events: list[NewsEvent], filepath: Path = NEWS_CSV_PATH) -> None:
    """Save news events to CSV file.

    Args:
        events: List of NewsEvent objects to save.
        filepath: Path to CSV file.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "event_id",
        "title",
        "summary",
        "event_type",
        "severity",
        "affected_countries",
        "affected_regions",
        "affected_ports",
        "published_at",
        "source_url",
        "source_name",
        "relevance_score",
        "extracted_at",
    ]

    with filepath.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for event in events:
            row = event.model_dump()
            # Convert lists to semicolon-separated strings
            row["affected_countries"] = ";".join(event.affected_countries)
            row["affected_regions"] = ";".join(event.affected_regions)
            row["affected_ports"] = ";".join(event.affected_ports)
            # Convert UUID and datetime to strings
            row["event_id"] = str(event.event_id)
            row["published_at"] = event.published_at.isoformat()
            row["extracted_at"] = event.extracted_at.isoformat()
            row["event_type"] = event.event_type.value
            row["severity"] = event.severity.value
            writer.writerow(row)

    log.info("Saved %d news events to %s", len(events), filepath)


def load_news_from_csv(filepath: Path = NEWS_CSV_PATH) -> list[NewsEvent]:
    """Load news events from CSV file.

    Args:
        filepath: Path to CSV file.

    Returns:
        List of NewsEvent objects.
    """
    if not filepath.exists():
        log.warning("News CSV not found at %s, generating synthetic data", filepath)
        events = generate_synthetic_news()
        save_news_to_csv(events, filepath)
        return events

    events = []
    with filepath.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Parse semicolon-separated lists
            affected_countries = (
                row["affected_countries"].split(";") if row["affected_countries"] else []
            )
            affected_regions = row["affected_regions"].split(";") if row["affected_regions"] else []
            affected_ports = row["affected_ports"].split(";") if row["affected_ports"] else []

            event = NewsEvent(
                event_id=UUID(str(row["event_id"])),
                title=row["title"],
                summary=row["summary"],
                event_type=NewsEventType(row["event_type"]),
                severity=NewsEventSeverity(row["severity"]),
                affected_countries=affected_countries,
                affected_regions=affected_regions,
                affected_ports=affected_ports,
                published_at=datetime.fromisoformat(row["published_at"]),
                source_url=row["source_url"] if row["source_url"] else None,
                source_name=row["source_name"] if row["source_name"] else None,
                relevance_score=float(row["relevance_score"]),
                extracted_at=datetime.fromisoformat(row["extracted_at"]),
            )
            events.append(event)

    log.info("Loaded %d news events from %s", len(events), filepath)
    return events


def get_embedding_model(device: str | None = None) -> SentenceTransformer:
    """Load sentence transformer embedding model.

    Args:
        device: Device to use ('cuda' or 'cpu'). Auto-detected if None.

    Returns:
        Loaded SentenceTransformer model.
    """
    if device is None:
        device = get_device()

    log.info("Loading embedding model %s on %s", EMBEDDING_MODEL_NAME, device)
    model = SentenceTransformer(EMBEDDING_MODEL_NAME, device=device)
    return model


def get_chroma_client() -> ClientAPI:
    """Get or create persistent ChromaDB client.

    Returns:
        ChromaDB ClientAPI instance.
    """
    CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(CHROMA_DB_PATH),
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    return client


def get_or_create_collection(client: ClientAPI) -> chromadb.Collection:
    """Get or create the news collection.

    Args:
        client: ChromaDB client.

    Returns:
        ChromaDB Collection instance.
    """
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def build_bm25_index(events: list[NewsEvent]) -> BM25Okapi:
    """Build BM25 index from news events.

    Args:
        events: List of NewsEvent objects.

    Returns:
        BM25Okapi index.
    """
    # Tokenize text for BM25 (title + summary)
    corpus = []
    for event in events:
        text = f"{event.title} {event.summary}".lower()
        tokens = text.split()
        corpus.append(tokens)

    bm25 = BM25Okapi(corpus)
    log.info("Built BM25 index with %d documents", len(corpus))
    return bm25


def save_bm25_index(bm25: BM25Okapi, filepath: Path = BM25_INDEX_PATH) -> None:
    """Save BM25 index to disk.

    Args:
        bm25: BM25Okapi index to save.
        filepath: Path to save index.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("wb") as f:
        pickle.dump(bm25, f)
    log.info("Saved BM25 index to %s", filepath)


def load_bm25_index(filepath: Path = BM25_INDEX_PATH) -> BM25Okapi | None:
    """Load BM25 index from disk.

    Args:
        filepath: Path to load index from.

    Returns:
        BM25Okapi index or None if not found.
    """
    if not filepath.exists():
        log.warning("BM25 index not found at %s", filepath)
        return None

    with filepath.open("rb") as f:
        bm25 = pickle.load(f)
    log.info("Loaded BM25 index from %s", filepath)
    return bm25


def ingest_news(
    csv_path: Path = NEWS_CSV_PATH,
    chroma_path: Path = CHROMA_DB_PATH,
    bm25_path: Path = BM25_INDEX_PATH,
    force_rebuild: bool = False,
) -> tuple[int, int]:
    """Ingest news events into ChromaDB and build BM25 index.

    Args:
        csv_path: Path to news CSV file.
        chroma_path: Path to ChromaDB directory.
        bm25_path: Path to BM25 index file.
        force_rebuild: If True, rebuild even if data exists.

    Returns:
        Tuple of (num_events_ingested, num_embeddings_created).
    """
    log.info("Starting news ingestion pipeline")
    log.info("CSV: %s, ChromaDB: %s, BM25: %s", csv_path, chroma_path, bm25_path)

    # Load or generate news events
    events = load_news_from_csv(csv_path)

    # Check if already ingested
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    existing_count = collection.count()
    if existing_count > 0 and not force_rebuild:
        log.info(
            "Collection already has %d documents, skipping ingestion (use force_rebuild=True to override)",
            existing_count,
        )
        # Still build BM25 if needed
        bm25 = load_bm25_index(bm25_path)
        if bm25 is None:
            bm25 = build_bm25_index(events)
            save_bm25_index(bm25, bm25_path)
        return existing_count, existing_count

    # Clear existing collection if force rebuild
    if force_rebuild and existing_count > 0:
        client.delete_collection(CHROMA_COLLECTION_NAME)
        collection = get_or_create_collection(client)
        log.info("Cleared existing collection for rebuild")

    # Load embedding model
    device = get_device()
    embedding_model = get_embedding_model(device)

    # Prepare data for ChromaDB
    log.info("Generating embeddings for %d events on %s", len(events), device)
    texts = [f"{e.title}. {e.summary}" for e in events]
    embeddings = embedding_model.encode(texts, show_progress_bar=True, batch_size=32, device=device)

    # Prepare metadata
    ids = [str(e.event_id) for e in events]
    metadatas = []
    for e in events:
        meta = {
            "title": e.title,
            "event_type": e.event_type.value,
            "severity": e.severity.value,
            "affected_countries": ";".join(e.affected_countries),
            "affected_regions": ";".join(e.affected_regions),
            "affected_ports": ";".join(e.affected_ports),
            "published_at": e.published_at.isoformat(),
            "source_name": e.source_name or "",
            "relevance_score": e.relevance_score,
        }
        metadatas.append(meta)

    # Add to ChromaDB in batches
    batch_size = 100
    for i in range(0, len(ids), batch_size):
        end = min(i + batch_size, len(ids))
        collection.add(
            ids=ids[i:end],
            embeddings=embeddings[i:end].tolist(),
            documents=texts[i:end],
            metadatas=cast(Any, metadatas[i:end]),
        )
        log.debug("Added batch %d-%d to ChromaDB", i, end)

    log.info(
        "Ingested %d events into ChromaDB collection '%s'", len(events), CHROMA_COLLECTION_NAME
    )

    # Build and save BM25 index
    bm25 = build_bm25_index(events)
    save_bm25_index(bm25, bm25_path)

    return len(events), len(events)


def main() -> int:
    """CLI entrypoint for news ingestion."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    import argparse  # noqa: PLC0415 - CLI entrypoint

    parser = argparse.ArgumentParser(description="Ingest supply chain news into ChromaDB and BM25")
    parser.add_argument(
        "--force-rebuild", action="store_true", help="Force rebuild of ChromaDB and BM25 index"
    )
    parser.add_argument(
        "--csv-path", type=Path, default=NEWS_CSV_PATH, help="Path to news CSV file"
    )
    parser.add_argument(
        "--chroma-path", type=Path, default=CHROMA_DB_PATH, help="Path to ChromaDB directory"
    )
    parser.add_argument(
        "--bm25-path", type=Path, default=BM25_INDEX_PATH, help="Path to BM25 index file"
    )
    args = parser.parse_args()

    try:
        ingested, embedded = ingest_news(
            csv_path=args.csv_path,
            chroma_path=args.chroma_path,
            bm25_path=args.bm25_path,
            force_rebuild=args.force_rebuild,
        )
    except Exception:
        log.exception("Ingestion failed")
        return 1
    else:
        log.info(
            "Ingestion complete: %d events ingested, %d embeddings created", ingested, embedded
        )
        return 0


if __name__ == "__main__":
    sys.exit(main())
