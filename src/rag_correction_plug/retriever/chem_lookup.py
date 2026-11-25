"""SQLite FTS5 trigram + DuckDB + RapidFuzz chemical entity & regulatory glossary lookup."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

import duckdb
from rapidfuzz import fuzz

from rag_correction_plug.ingest.normalizer import normalize_chem_thai_text
from rag_correction_plug.schemas import EntityCandidate

SEED_GLOSSARY_RECORDS: list[dict[str, str]] = [
    {
        "chem_id": "CHEM-PB-001",
        "cas_no": "7439-92-1",
        "canonical_name": "Lead (Pb)",
        "iupac_name": "lead",
        "molecular_formula": "Pb",
        "thai_standard_name": "ตะกั่ว",
        "synonyms": "Pb;ตะกั่ว;lead ion;plumbum",
        "allowed_units": "mg/L, µg/L, mg/kg",
        "gov_standard_limit": "<= 0.01 mg/L (MOPH 414 Drinking Water); <= 1.0 mg/kg (Food)",
        "source_standard": "MOPH Notification No. 414 B.E. 2563 / EPA 200.8",
    },
    {
        "chem_id": "CHEM-CD-002",
        "cas_no": "7440-43-9",
        "canonical_name": "Cadmium (Cd)",
        "iupac_name": "cadmium",
        "molecular_formula": "Cd",
        "thai_standard_name": "แคดเมียม",
        "synonyms": "Cd;แคดเมียม;cadmium",
        "allowed_units": "mg/L, µg/L, mg/kg",
        "gov_standard_limit": "<= 0.003 mg/L (Drinking Water); <= 0.05 mg/kg (Fish/Meat)",
        "source_standard": "MOPH Notification No. 414 B.E. 2563",
    },
    {
        "chem_id": "CHEM-AS-003",
        "cas_no": "7440-38-2",
        "canonical_name": "Arsenic (As)",
        "iupac_name": "arsenic",
        "molecular_formula": "As",
        "thai_standard_name": "สารหนู",
        "synonyms": "As;สารหนู;inorganic arsenic",
        "allowed_units": "mg/L, µg/L, mg/kg",
        "gov_standard_limit": "<= 0.01 mg/L (Drinking Water); <= 2.0 mg/kg (Total As in aquatic food)",
        "source_standard": "MOPH Notification No. 414 B.E. 2563 / PCD",
    },
    {
        "chem_id": "CHEM-HG-004",
        "cas_no": "7439-97-6",
        "canonical_name": "Mercury (Hg)",
        "iupac_name": "mercury",
        "molecular_formula": "Hg",
        "thai_standard_name": "ปรอท",
        "synonyms": "Hg;ปรอท;quicksilver",
        "allowed_units": "mg/L, µg/L, mg/kg",
        "gov_standard_limit": "<= 0.001 mg/L (Drinking Water); <= 0.5 mg/kg (Seafood)",
        "source_standard": "MOPH Notification No. 414 B.E. 2563",
    },
    {
        "chem_id": "CHEM-NO3-005",
        "cas_no": "14797-55-8",
        "canonical_name": "Nitrate",
        "iupac_name": "nitrate",
        "molecular_formula": "NO3-",
        "thai_standard_name": "ไนเตรต",
        "synonyms": "NO3-;nitrate as N;ไนเตรต",
        "allowed_units": "mg/L, mg NO3-/L, mg N/L",
        "gov_standard_limit": "<= 50 mg/L as NO3- (WHO/MOPH); <= 5.0 mg N/L (PCD Surface Water Class 2)",
        "source_standard": "PCD Surface Water Quality Standard / EPA 353.2",
    },
    {
        "chem_id": "CHEM-NO2-006",
        "cas_no": "14797-65-0",
        "canonical_name": "Nitrite",
        "iupac_name": "nitrite",
        "molecular_formula": "NO2-",
        "thai_standard_name": "ไนไตรท์",
        "synonyms": "NO2-;ไนไตรท์;ไนไตรต์;sodium nitrite",
        "allowed_units": "mg/L, mg/kg",
        "gov_standard_limit": "<= 3.0 mg/L as NO2- (Drinking Water); <= 80 mg/kg (Cured meat)",
        "source_standard": "MOPH Notification / EPA 353.2",
    },
    {
        "chem_id": "CHEM-CL-007",
        "cas_no": "16887-00-6",
        "canonical_name": "Chloride",
        "iupac_name": "chloride",
        "molecular_formula": "Cl-",
        "thai_standard_name": "คลอไรด์",
        "synonyms": "Cl-;chloride ion;คลอไรด์",
        "allowed_units": "mg/L",
        "gov_standard_limit": "<= 250 mg/L (Drinking Water & Effluent)",
        "source_standard": "MOPH Drinking Water / APHA 4500-Cl-",
    },
    {
        "chem_id": "CHEM-SO4-008",
        "cas_no": "14808-79-8",
        "canonical_name": "Sulfate",
        "iupac_name": "sulfate",
        "molecular_formula": "SO42-",
        "thai_standard_name": "ซัลเฟต",
        "synonyms": "SO42-;sulphate;ซัลเฟต",
        "allowed_units": "mg/L",
        "gov_standard_limit": "<= 250 mg/L (Drinking Water)",
        "source_standard": "APHA 4500-SO42-",
    },
    {
        "chem_id": "CHEM-HCHO-009",
        "cas_no": "50-00-0",
        "canonical_name": "Formaldehyde",
        "iupac_name": "methanal",
        "molecular_formula": "CH2O",
        "thai_standard_name": "ฟอร์มาลดีไฮด์",
        "synonyms": "CH2O;formalin;ฟอร์มาลดีไฮด์;ฟอร์มาลิน",
        "allowed_units": "mg/L, mg/kg",
        "gov_standard_limit": "Not detected / Prohibited in fresh food (MOPH Notification No. 151)",
        "source_standard": "MOPH Food Act Notification / DMSc SOP",
    },
    {
        "chem_id": "CHEM-NH3-010",
        "cas_no": "7664-41-7",
        "canonical_name": "Ammonia",
        "iupac_name": "azane",
        "molecular_formula": "NH3",
        "thai_standard_name": "แอมโมเนีย",
        "synonyms": "NH3;NH3-N;แอมโมเนีย;ammonia nitrogen",
        "allowed_units": "mg/L, mg N/L",
        "gov_standard_limit": "<= 0.5 mg N/L (PCD Surface Water Class 2)",
        "source_standard": "PCD Surface Water Quality Standard",
    },
    {
        "chem_id": "CHEM-H2SO4-011",
        "cas_no": "7664-93-9",
        "canonical_name": "Sulfuric acid",
        "iupac_name": "sulfuric acid",
        "molecular_formula": "H2SO4",
        "thai_standard_name": "กรดซัลฟิวริก",
        "synonyms": "H2SO4;sulphuric acid;กรดซัลฟิวริก;กรดกำมะถัน",
        "allowed_units": "N, mol/L, % v/v",
        "gov_standard_limit": "Reagent grade >= 95-98% w/w for digestion",
        "source_standard": "ISO/IEC 17025 Reagent Control WI",
    },
    {
        "chem_id": "CHEM-HCL-012",
        "cas_no": "7647-01-0",
        "canonical_name": "Hydrochloric acid",
        "iupac_name": "hydrogen chloride",
        "molecular_formula": "HCl",
        "thai_standard_name": "กรดไฮโดรคลอริก",
        "synonyms": "HCl;กรดไฮโดรคลอริก;กรดเกลือ",
        "allowed_units": "N, mol/L, % v/v",
        "gov_standard_limit": "Reagent grade 37% w/w",
        "source_standard": "ISO/IEC 17025 Reagent Control WI",
    },
    {
        "chem_id": "CHEM-CAP-013",
        "cas_no": "56-75-7",
        "canonical_name": "Chloramphenicol",
        "iupac_name": "2,2-dichloro-N-[(1R,2R)-1,3-dihydroxy-1-(4-nitrophenyl)propan-2-yl]acetamide",
        "molecular_formula": "C11H12Cl2N2O5",
        "thai_standard_name": "คลอแรมเฟนิคอล",
        "synonyms": "CAP;คลอแรมเฟนิคอล;chloramphenicol residue",
        "allowed_units": "µg/kg, µg/L, ppb",
        "gov_standard_limit": "Zero tolerance / RPA 0.15 µg/kg (DLD / ACFS MRL)",
        "source_standard": "ACFS / DLD LC-MS/MS Veterinary Residue SOP",
    },
    {
        "chem_id": "CHEM-ENR-014",
        "cas_no": "93106-60-6",
        "canonical_name": "Enrofloxacin",
        "iupac_name": "1-cyclopropyl-7-(4-ethylpiperazin-1-yl)-6-fluoro-4-oxoquinoline-3-carboxylic acid",
        "molecular_formula": "C19H22FN3O3",
        "thai_standard_name": "เอนโรฟลอกซาซิน",
        "synonyms": "ENR;เอนโรฟลอกซาซิน;fluoroquinolone",
        "allowed_units": "µg/kg, ppb",
        "gov_standard_limit": "MRL <= 100 µg/kg muscle (ACFS TAS 9032)",
        "source_standard": "ACFS / DLD HPLC-MS/MS Method",
    },
    {
        "chem_id": "CHEM-SMZ-015",
        "cas_no": "57-68-1",
        "canonical_name": "Sulfamethazine",
        "iupac_name": "4-amino-N-(4,6-dimethylpyrimidin-2-yl)benzenesulfonamide",
        "molecular_formula": "C12H14N4O2S",
        "thai_standard_name": "ซัลฟาเมทาซีน",
        "synonyms": "SMZ;sulfadimidine;ซัลฟาเมทาซีน",
        "allowed_units": "µg/kg, ppb",
        "gov_standard_limit": "Total sulfonamides MRL <= 100 µg/kg (MOPH/ACFS)",
        "source_standard": "DLD Veterinary Drug Residue WI",
    },
    {
        "chem_id": "CHEM-AFB1-016",
        "cas_no": "1162-65-8",
        "canonical_name": "Aflatoxin B1",
        "iupac_name": "(6aR,9aS)-2,3,6a,9a-tetrahydro-4-methoxycyclopenta[c]furo[3',2':4,5]furo[2,3-h][1]benzopyran-1,11-dione",
        "molecular_formula": "C17H12O6",
        "thai_standard_name": "อะฟลาทอกซิน บี1",
        "synonyms": "AFB1;อะฟลาทอกซิน;aflatoxin",
        "allowed_units": "µg/kg, ppb",
        "gov_standard_limit": "<= 20 µg/kg total aflatoxins (MOPH Notification No. 414)",
        "source_standard": "DMSc Mycotoxin HPLC-FLD SOP",
    },
    {
        "chem_id": "CHEM-MEL-017",
        "cas_no": "108-78-1",
        "canonical_name": "Melamine",
        "iupac_name": "1,3,5-triazine-2,4,6-triamine",
        "molecular_formula": "C3H6N6",
        "thai_standard_name": "เมลามีน",
        "synonyms": "เมลามีน;tripolycyanamide",
        "allowed_units": "mg/kg, µg/kg",
        "gov_standard_limit": "<= 1.0 mg/kg infant formula / <= 2.5 mg/kg other food",
        "source_standard": "MOPH Notification on Melamine",
    },
    {
        "chem_id": "CHEM-NA2S2O4-018",
        "cas_no": "7775-14-6",
        "canonical_name": "Sodium hydrosulfite",
        "iupac_name": "sodium dithionite",
        "molecular_formula": "Na2S2O4",
        "thai_standard_name": "โซเดียมไฮโดรซัลไฟต์ (สารฟอกขาว)",
        "synonyms": "สารฟอกขาว;โซเดียมไฮโดรซัลไฟต์;sodium dithionite",
        "allowed_units": "mg/kg",
        "gov_standard_limit": "Prohibited in food (MOPH Notification)",
        "source_standard": "DMSc Food Additive QA WI",
    },
    {
        "chem_id": "STD-ISO17025-019",
        "cas_no": "N/A",
        "canonical_name": "ISO/IEC 17025:2017",
        "iupac_name": "ISO/IEC 17025:2017",
        "molecular_formula": "STD-17025",
        "thai_standard_name": "มาตรฐานห้องปฏิบัติการ ISO/IEC 17025:2017",
        "synonyms": "ISO/IEC 17025;ISO 17025;ความสามารถห้องปฏิบัติการทดสอบและสอบเทียบ",
        "allowed_units": "% Recovery, % RSD, U (k=2)",
        "gov_standard_limit": "Coverage factor k=2 (95% confidence) for expanded uncertainty",
        "source_standard": "TISI / DMSc BLQS Accreditation Manual",
    },
    {
        "chem_id": "STD-EPA2008-020",
        "cas_no": "N/A",
        "canonical_name": "EPA Method 200.8 (ICP-MS)",
        "iupac_name": "EPA 200.8",
        "molecular_formula": "ICP-MS",
        "thai_standard_name": "วิธีทดสอบโลหะหนักโดยเครื่อง ICP-MS (EPA 200.8)",
        "synonyms": "EPA 200.8;ICP-MS;Inductively Coupled Plasma Mass Spectrometry",
        "allowed_units": "µg/L, mg/L",
        "gov_standard_limit": "Spike recovery 85-115%, RPD <= 20%",
        "source_standard": "US EPA 200.8 / Laboratory QA Manual",
    },
    {
        "chem_id": "CHEM-MEOH-021",
        "cas_no": "67-56-1",
        "canonical_name": "Methanol",
        "iupac_name": "methanol",
        "molecular_formula": "CH3OH",
        "thai_standard_name": "เมทานอล",
        "synonyms": "MeOH;CH3OH;Methanol, AR grade;Methanol, HPLC grade;Methanol, LC/MS grade;เมทานอล",
        "allowed_units": "L/bottle, mL, g/mol, %",
        "gov_standard_limit": "C010/67-69 LC/MS grade: MW 32.02-32.06 g/mol, purity >= 99.9%, evaporation residue <= 0.0005%, water <= 0.02%",
        "source_standard": "DLD Spec C010/67-69 / แบบ บก.06",
    },
    {
        "chem_id": "CHEM-ETOH-022",
        "cas_no": "64-17-5",
        "canonical_name": "Ethanol",
        "iupac_name": "ethanol",
        "molecular_formula": "C2H5OH",
        "thai_standard_name": "เอทานอล",
        "synonyms": "EtOH;C2H5OH;Ethanol, AR grade;ethyl alcohol;เอทานอล",
        "allowed_units": "L/bottle, mL, %",
        "gov_standard_limit": "AR grade (2.5 L/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.3",
    },
    {
        "chem_id": "CHEM-ET2O-023",
        "cas_no": "60-29-7",
        "canonical_name": "Diethyl ether",
        "iupac_name": "ethoxyethane",
        "molecular_formula": "C4H10O",
        "thai_standard_name": "ไดเอทิลอีเทอร์",
        "synonyms": "Et2O;Diethyl ether, AR grade;ether;ไดเอทิลอีเทอร์",
        "allowed_units": "L/bottle, mL",
        "gov_standard_limit": "AR grade (2.5 L/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.4",
    },
    {
        "chem_id": "CHEM-2NBA-024",
        "cas_no": "552-89-6",
        "canonical_name": "2-Nitrobenzaldehyde",
        "iupac_name": "2-nitrobenzaldehyde",
        "molecular_formula": "C7H5NO3",
        "thai_standard_name": "2-ไนโตรเบนซาลดีไฮด์",
        "synonyms": "2-NBA;o-nitrobenzaldehyde;2-Nitrobenzaldehyde;2-ไนโตรเบนซาลดีไฮด์",
        "allowed_units": "g/bottle, mg, mL",
        "gov_standard_limit": "Nitrofuran metabolites derivatization reagent (25 g/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.5",
    },
    {
        "chem_id": "CHEM-DMSO-025",
        "cas_no": "67-68-5",
        "canonical_name": "Dimethyl sulfoxide",
        "iupac_name": "methylsulfinylmethane",
        "molecular_formula": "C2H6OS",
        "thai_standard_name": "ไดเมทิลซัลฟอกไซด์",
        "synonyms": "DMSO;Dimethyl sulfoxide, AR grade;methyl sulfoxide;ไดเมทิลซัลฟอกไซด์",
        "allowed_units": "L/bottle, mL",
        "gov_standard_limit": "AR grade (1 L/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.6",
    },
    {
        "chem_id": "CHEM-ETOAC-026",
        "cas_no": "141-78-6",
        "canonical_name": "Ethyl acetate",
        "iupac_name": "ethyl acetate",
        "molecular_formula": "C4H8O2",
        "thai_standard_name": "เอทิลอะซิเตต",
        "synonyms": "EtOAc;Ethyl acetate, AR grade;เอทิลอะซิเตต",
        "allowed_units": "L/bottle, mL",
        "gov_standard_limit": "AR grade (2.5 L/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.7",
    },
    {
        "chem_id": "CHEM-NH4OH-027",
        "cas_no": "1336-21-6",
        "canonical_name": "Ammonia solution",
        "iupac_name": "ammonium hydroxide solution",
        "molecular_formula": "NH4OH",
        "thai_standard_name": "สารละลายแอมโมเนีย",
        "synonyms": "NH4OH;Ammonia solution, AR grade;ammonium hydroxide;สารละลายแอมโมเนีย",
        "allowed_units": "L/bottle, mL, %",
        "gov_standard_limit": "AR grade (2.5 L/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.8",
    },
    {
        "chem_id": "CHEM-NH4OAC-028",
        "cas_no": "631-61-8",
        "canonical_name": "Ammonium acetate",
        "iupac_name": "ammonium acetate",
        "molecular_formula": "CH3COONH4",
        "thai_standard_name": "แอมโมเนียมอะซิเตต",
        "synonyms": "NH4OAc;Ammonium acetate, LC/MS grade;แอมโมเนียมอะซิเตต",
        "allowed_units": "g/bottle, mmol/L, mM",
        "gov_standard_limit": "LC/MS grade (50 g/bottle) mobile phase modifier per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.9",
    },
    {
        "chem_id": "CHEM-K2HPO4-029",
        "cas_no": "7758-11-4",
        "canonical_name": "di-Potassium hydrogen phosphate anhydrous",
        "iupac_name": "dipotassium hydrogen phosphate",
        "molecular_formula": "K2HPO4",
        "thai_standard_name": "ไดโพแทสเซียมไฮโดรเจนฟอสเฟต แอนไฮดรัส",
        "synonyms": "K2HPO4;dipotassium phosphate;di-Potassium hydrogen phosphate anhydrous, AR grade",
        "allowed_units": "g/bottle, kg",
        "gov_standard_limit": "AR grade (500 g/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.10",
    },
    {
        "chem_id": "CHEM-NAOH-030",
        "cas_no": "1310-73-2",
        "canonical_name": "Sodium hydroxide",
        "iupac_name": "sodium hydroxide",
        "molecular_formula": "NaOH",
        "thai_standard_name": "โซเดียมไฮดรอกไซด์",
        "synonyms": "NaOH;Sodium hydroxide, AR grade;caustic soda;โซเดียมไฮดรอกไซด์",
        "allowed_units": "kg/bottle, g, mol/L, N",
        "gov_standard_limit": "AR grade (1 kg/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.12",
    },
    {
        "chem_id": "CHEM-ACN-031",
        "cas_no": "75-05-8",
        "canonical_name": "Acetonitrile",
        "iupac_name": "acetonitrile",
        "molecular_formula": "CH3CN",
        "thai_standard_name": "อะซิโตไนไตรล์",
        "synonyms": "ACN;CH3CN;MeCN;Acetonitrile, HPLC grade;อะซิโตไนไตรล์",
        "allowed_units": "L/bottle, mL, %",
        "gov_standard_limit": "HPLC grade (2.5 L/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.13",
    },
    {
        "chem_id": "CHEM-KCL-032",
        "cas_no": "7447-40-7",
        "canonical_name": "Potassium chloride",
        "iupac_name": "potassium chloride",
        "molecular_formula": "KCl",
        "thai_standard_name": "โพแทสเซียมคลอไรด์",
        "synonyms": "KCl;Potassium chloride, AR grade;โพแทสเซียมคลอไรด์",
        "allowed_units": "kg/bottle, g, mol/L",
        "gov_standard_limit": "AR grade (1 kg/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.14",
    },
    {
        "chem_id": "CHEM-NACL-033",
        "cas_no": "7647-14-5",
        "canonical_name": "Sodium chloride",
        "iupac_name": "sodium chloride",
        "molecular_formula": "NaCl",
        "thai_standard_name": "โซเดียมคลอไรด์",
        "synonyms": "NaCl;Sodium chloride, AR grade;โซเดียมคลอไรด์",
        "allowed_units": "kg/bottle, g, % w/v",
        "gov_standard_limit": "AR grade (1 kg/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.15",
    },
    {
        "chem_id": "CHEM-HEX-034",
        "cas_no": "110-54-3",
        "canonical_name": "n-Hexane",
        "iupac_name": "hexane",
        "molecular_formula": "C6H14",
        "thai_standard_name": "เอ็น-เฮกเซน",
        "synonyms": "n-Hexane;Hexane;n-Hexane, AR grade;C6H14;เอ็น-เฮกเซน",
        "allowed_units": "L/bottle, mL",
        "gov_standard_limit": "AR grade (2.5 L/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.16",
    },
    {
        "chem_id": "CHEM-NA2HPO4-035",
        "cas_no": "7558-79-4",
        "canonical_name": "di-Sodium hydrogen phosphate anhydrous",
        "iupac_name": "disodium hydrogen phosphate",
        "molecular_formula": "Na2HPO4",
        "thai_standard_name": "ไดโซเดียมไฮโดรเจนฟอสเฟต แอนไฮดรัส",
        "synonyms": "Na2HPO4;disodium phosphate;di-Sodium hydrogen phosphate anhydrous, AR grade",
        "allowed_units": "g/bottle, kg",
        "gov_standard_limit": "AR grade (500 g/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.17",
    },
    {
        "chem_id": "CHEM-HCOOH-036",
        "cas_no": "64-18-6",
        "canonical_name": "Formic acid",
        "iupac_name": "formic acid",
        "molecular_formula": "HCOOH",
        "thai_standard_name": "กรดฟอร์มิก",
        "synonyms": "HCOOH;Formic acid, LC-MS grade;methanoic acid;กรดฟอร์มิก",
        "allowed_units": "mL/bottle, % v/v",
        "gov_standard_limit": "LC-MS grade (50 mL/bottle) mobile phase additive per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.18",
    },
    {
        "chem_id": "CHEM-FFD3-037",
        "cas_no": "2213400-85-0",
        "canonical_name": "Florfenicol-D3",
        "iupac_name": "2,2-dichloro-N-[(1R,2S)-3-fluoro-1-hydroxy-1-[4-(trideuteriomethylsulfonyl)phenyl]propan-2-yl]acetamide",
        "molecular_formula": "C12H11D3Cl2FNO4S",
        "thai_standard_name": "ฟลอร์เฟนิคอล-ดี3",
        "synonyms": "Florfenicol- D3;Florfenicol-d3;1217619-10-7;ฟลอร์เฟนิคอล-ดี3",
        "allowed_units": "mg/bottle, µg/kg",
        "gov_standard_limit": "Deuterated internal standard (MW 361.23 g/mol) for LC-MS/MS phenicol residue analysis",
        "source_standard": "DLD แบบ บก.06 Item 4.19",
    },
    {
        "chem_id": "CHEM-TPD3-038",
        "cas_no": "2211914-19-9",
        "canonical_name": "Thiamphenicol-methyl-d3",
        "iupac_name": "2,2-dichloro-N-[(1R,2R)-1,3-dihydroxy-1-[4-(trideuteriomethylsulfonyl)phenyl]propan-2-yl]acetamide",
        "molecular_formula": "C12H12D3Cl2NO5S",
        "thai_standard_name": "ไทแอมเฟนิคอล-เมทิล-ดี3",
        "synonyms": "Thiamphenicol-d3;Thiamphenicol-methyl-d3;ไทแอมเฟนิคอล-เมทิล-ดี3",
        "allowed_units": "mg/bottle, µg/kg",
        "gov_standard_limit": "Deuterated internal standard (MW 359.24 g/mol) for LC-MS/MS phenicol residue analysis",
        "source_standard": "DLD แบบ บก.06 Item 4.20",
    },
    {
        "chem_id": "CHEM-NA2HPO4-12H2O-039",
        "cas_no": "10039-32-4",
        "canonical_name": "di-Sodium hydrogen phosphate dodecahydrate",
        "iupac_name": "disodium hydrogen phosphate dodecahydrate",
        "molecular_formula": "Na2HPO4·12H2O",
        "thai_standard_name": "ไดโซเดียมไฮโดรเจนฟอสเฟต โดเดคาไฮเดรต",
        "synonyms": "Na2HPO4.12H2O;di-Sodium hydrogen phosphate dodecahydrate, AR grade",
        "allowed_units": "g/bottle, kg",
        "gov_standard_limit": "AR grade (500 g/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.21",
    },
    {
        "chem_id": "CHEM-NAH2PO4-040",
        "cas_no": "7558-80-7",
        "canonical_name": "Sodium dihydrogen phosphate anhydrous",
        "iupac_name": "sodium dihydrogen phosphate",
        "molecular_formula": "NaH2PO4",
        "thai_standard_name": "โซเดียมไดไฮโดรเจนฟอสเฟต แอนไฮดรัส",
        "synonyms": "NaH2PO4;monosodium phosphate;Sodium dihydrogen phosphate, Anhydrous, AR grade",
        "allowed_units": "g/bottle, kg",
        "gov_standard_limit": "AR grade (500 g/bottle) per DLD TOR",
        "source_standard": "DLD แบบ บก.06 Item 4.22",
    },
]


def _ocr_confusion_variants(text: str) -> list[str]:
    """Generate normalized query variants counteracting common Latin/digit OCR confusions."""
    norm = normalize_chem_thai_text(text)
    if not norm:
        return []
    variants = [norm]

    # Ion/halide confusions: C1- -> Cl-, NO3- / N03-
    v1 = re.sub(r"\bC1([+-]?)\b", r"Cl\1", norm)
    v1 = re.sub(r"([A-Za-z])0([A-Za-z0-9+-])", r"\1O\2", v1)
    if v1 not in variants:
        variants.append(v1)

    # CAS / numeric token OCR confusions: O->0, I/l->1
    v2 = norm
    if re.search(r"\d", norm):
        v2 = re.sub(r"(?<=\d)[Il](?=\b|\d|-)|(?<=-)[Il](?=\b|\d)", "1", v2)
        v2 = re.sub(r"(?<=\d)O(?=\b|\d|-)|(?<=-)O(?=\b|\d)", "0", v2)
    if v2 not in variants:
        variants.append(v2)

    # ISO standard confusion: ISO/1EC 17O25 -> ISO/IEC 17025
    v3 = re.sub(r"ISO\s*/\s*1EC", "ISO/IEC", v2, flags=re.IGNORECASE)
    v3 = re.sub(r"(17)[O0](25)", r"\g<1>0\g<2>", v3)
    if v3 not in variants:
        variants.append(v3)

    return variants


class ChemicalEntityStore:
    """SQLite FTS5 (`tokenize='trigram'`) + DuckDB analytics + RapidFuzz entity matcher."""

    def __init__(self, sqlite_path: Path, duckdb_path: Path | None = None) -> None:
        self.sqlite_path = Path(sqlite_path).resolve()
        self.duckdb_path = Path(duckdb_path).resolve() if duckdb_path else None
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        if self.duckdb_path:
            self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_sqlite_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.sqlite_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_sqlite_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chemical_glossary (
                    chem_id TEXT PRIMARY KEY,
                    cas_no TEXT NOT NULL,
                    canonical_name TEXT NOT NULL,
                    iupac_name TEXT NOT NULL,
                    molecular_formula TEXT NOT NULL,
                    thai_standard_name TEXT NOT NULL,
                    synonyms TEXT NOT NULL DEFAULT '',
                    allowed_units TEXT NOT NULL,
                    gov_standard_limit TEXT NOT NULL,
                    source_standard TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chemical_glossary_fts USING fts5(
                    chem_id UNINDEXED,
                    cas_no,
                    canonical_name,
                    iupac_name,
                    molecular_formula,
                    thai_standard_name,
                    synonyms,
                    content='chemical_glossary',
                    content_rowid='rowid',
                    tokenize='trigram'
                )
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS glossary_ai AFTER INSERT ON chemical_glossary BEGIN
                    INSERT INTO chemical_glossary_fts(
                        rowid, chem_id, cas_no, canonical_name, iupac_name,
                        molecular_formula, thai_standard_name, synonyms
                    ) VALUES (
                        new.rowid, new.chem_id, new.cas_no, new.canonical_name,
                        new.iupac_name, new.molecular_formula, new.thai_standard_name, new.synonyms
                    );
                END;
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS glossary_ad AFTER DELETE ON chemical_glossary BEGIN
                    INSERT INTO chemical_glossary_fts(
                        chemical_glossary_fts, rowid, chem_id, cas_no, canonical_name,
                        iupac_name, molecular_formula, thai_standard_name, synonyms
                    ) VALUES (
                        'delete', old.rowid, old.chem_id, old.cas_no, old.canonical_name,
                        old.iupac_name, old.molecular_formula, old.thai_standard_name, old.synonyms
                    );
                END;
                """
            )
            conn.execute(
                """
                CREATE TRIGGER IF NOT EXISTS glossary_au AFTER UPDATE ON chemical_glossary BEGIN
                    INSERT INTO chemical_glossary_fts(
                        chemical_glossary_fts, rowid, chem_id, cas_no, canonical_name,
                        iupac_name, molecular_formula, thai_standard_name, synonyms
                    ) VALUES (
                        'delete', old.rowid, old.chem_id, old.cas_no, old.canonical_name,
                        old.iupac_name, old.molecular_formula, old.thai_standard_name, old.synonyms
                    );
                    INSERT INTO chemical_glossary_fts(
                        rowid, chem_id, cas_no, canonical_name, iupac_name,
                        molecular_formula, thai_standard_name, synonyms
                    ) VALUES (
                        new.rowid, new.chem_id, new.cas_no, new.canonical_name,
                        new.iupac_name, new.molecular_formula, new.thai_standard_name, new.synonyms
                    );
                END;
                """
            )
            conn.commit()

    def upsert_entities(self, records: list[dict[str, str]]) -> int:
        """Insert or update chemical/regulatory glossary records into SQLite + FTS5 trigram index."""
        if not records:
            return 0
        with self._connect() as conn:
            for rec in records:
                conn.execute(
                    """
                    INSERT INTO chemical_glossary (
                        chem_id, cas_no, canonical_name, iupac_name, molecular_formula,
                        thai_standard_name, synonyms, allowed_units, gov_standard_limit, source_standard
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(chem_id) DO UPDATE SET
                        cas_no = excluded.cas_no,
                        canonical_name = excluded.canonical_name,
                        iupac_name = excluded.iupac_name,
                        molecular_formula = excluded.molecular_formula,
                        thai_standard_name = excluded.thai_standard_name,
                        synonyms = excluded.synonyms,
                        allowed_units = excluded.allowed_units,
                        gov_standard_limit = excluded.gov_standard_limit,
                        source_standard = excluded.source_standard
                    """,
                    (
                        rec["chem_id"],
                        rec["cas_no"],
                        rec["canonical_name"],
                        rec["iupac_name"],
                        rec["molecular_formula"],
                        rec["thai_standard_name"],
                        rec.get("synonyms", ""),
                        rec["allowed_units"],
                        rec["gov_standard_limit"],
                        rec.get("source_standard", ""),
                    ),
                )
            conn.commit()
        if self.duckdb_path is not None:
            self.sync_to_duckdb()
        return len(records)

    def seed_default_analytical_chemistry_glossary(self) -> int:
        """Populate default analytical chemistry & Thai regulatory seed dataset if empty or upsert."""
        return self.upsert_entities(SEED_GLOSSARY_RECORDS)

    def count_entities(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM chemical_glossary").fetchone()
            return int(row[0]) if row else 0

    def sync_to_duckdb(self) -> int:
        """Mirror SQLite glossary into DuckDB for fast vectorized analytical reporting."""
        if self.duckdb_path is None:
            return 0
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute("SELECT * FROM chemical_glossary").fetchall()]

        con = duckdb.connect(str(self.duckdb_path))
        try:
            con.execute(
                """
                CREATE OR REPLACE TABLE chem_glossary_analytics (
                    chem_id VARCHAR PRIMARY KEY,
                    cas_no VARCHAR,
                    canonical_name VARCHAR,
                    iupac_name VARCHAR,
                    molecular_formula VARCHAR,
                    thai_standard_name VARCHAR,
                    synonyms VARCHAR,
                    allowed_units VARCHAR,
                    gov_standard_limit VARCHAR,
                    source_standard VARCHAR
                )
                """
            )
            if rows:
                con.executemany(
                    """
                    INSERT INTO chem_glossary_analytics VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            r["chem_id"],
                            r["cas_no"],
                            r["canonical_name"],
                            r["iupac_name"],
                            r["molecular_formula"],
                            r["thai_standard_name"],
                            r["synonyms"],
                            r["allowed_units"],
                            r["gov_standard_limit"],
                            r["source_standard"],
                        )
                        for r in rows
                    ],
                )
        finally:
            con.close()
        return len(rows)

    def query_duckdb_stats(self) -> dict[str, Any]:
        """Run an analytical summary query against DuckDB."""
        if self.duckdb_path is None or not self.duckdb_path.exists():
            return {"total_entities": self.count_entities(), "with_cas": 0}
        con = duckdb.connect(str(self.duckdb_path), read_only=True)
        try:
            res = con.execute(
                """
                SELECT
                    COUNT(*) AS total_entities,
                    SUM(CASE WHEN cas_no != 'N/A' THEN 1 ELSE 0 END) AS with_cas
                FROM chem_glossary_analytics
                """
            ).fetchone()
            return {"total_entities": int(res[0] or 0), "with_cas": int(res[1] or 0)}
        finally:
            con.close()

    def _fts_trigram_candidates(self, conn: sqlite3.Connection, queries: list[str], limit: int = 25) -> dict[str, dict[str, Any]]:
        """Query SQLite FTS5 trigram index across candidate strings (`>= 3` chars per FTS5 term)."""
        found: dict[str, dict[str, Any]] = {}
        terms: list[str] = []
        for q in queries:
            for tok in re.findall(r"[A-Za-z0-9ก-๛._/-]{3,}", q):
                clean = tok.replace('"', "").strip()
                if len(clean) >= 3 and clean not in terms:
                    terms.append(clean)
            if len(q.strip()) >= 3 and q.strip() not in terms:
                terms.append(q.replace('"', "").strip())

        for term in terms[:12]:
            escaped = term.replace('"', '""')
            fts_expr = f'"{escaped}"'
            try:
                rows = conn.execute(
                    """
                    SELECT g.*
                    FROM chemical_glossary_fts f
                    JOIN chemical_glossary g ON g.rowid = f.rowid
                    WHERE chemical_glossary_fts MATCH ?
                    LIMIT ?
                    """,
                    (fts_expr, limit),
                ).fetchall()
                for row in rows:
                    found[row["chem_id"]] = dict(row)
            except sqlite3.OperationalError:
                continue
        return found

    def lookup(
        self,
        garbled_span: str,
        surrounding_context: str = "",
        *,
        top_k: int = 5,
        score_cutoff: float = 55.0,
    ) -> list[EntityCandidate]:
        """Resolve garbled OCR text against SQLite FTS5 trigram + RapidFuzz `WRatio`."""
        query_variants = _ocr_confusion_variants(garbled_span)
        context_variants = _ocr_confusion_variants(surrounding_context) if surrounding_context else []
        if not query_variants:
            return []

        with self._connect() as conn:
            fts_hits = self._fts_trigram_candidates(conn, query_variants + context_variants[:2])
            all_rows = [dict(r) for r in conn.execute("SELECT * FROM chemical_glossary").fetchall()]

        if not all_rows:
            return []

        # Extract salient candidate sub-tokens from garbled_span (e.g. "7439-92-I", "C1-", "Nitratc", Thai tokens)
        sub_tokens: list[str] = list(query_variants)
        for v in query_variants:
            for tok in re.findall(r"[A-Za-z0-9ก-๛][A-Za-z0-9ก-๛./+-]{1,}", v):
                if tok not in sub_tokens:
                    sub_tokens.append(tok)

        scored: list[EntityCandidate] = []
        for row in all_rows:
            cid = row["chem_id"]
            syn_list = [s.strip() for s in row.get("synonyms", "").split(";") if s.strip()]
            surface_forms = [
                ("cas_no", row["cas_no"]),
                ("canonical_name", row["canonical_name"]),
                ("iupac_name", row["iupac_name"]),
                ("molecular_formula", row["molecular_formula"]),
                ("thai_standard_name", row["thai_standard_name"]),
                *[("synonym", s) for s in syn_list],
            ]

            best_score = 0.0
            best_via = "rapidfuzz"

            for q_str in sub_tokens:
                q_low = q_str.lower()
                for field_name, target in surface_forms:
                    if not target or target == "N/A":
                        continue
                    t_low = target.lower()
                    if q_low == t_low:
                        sc = 100.0
                        via = f"exact:{field_name}"
                    elif len(q_low) >= 4 and len(t_low) >= 4 and (q_low in t_low or t_low in q_low):
                        ratio = min(len(q_low), len(t_low)) / max(len(q_low), len(t_low))
                        sc = max(84.0, 96.0 * ratio)
                        via = f"substring:{field_name}"
                    else:
                        sc = float(fuzz.WRatio(q_low, t_low))
                        via = f"rapidfuzz:{field_name}"

                    if cid in fts_hits and sc >= score_cutoff - 10.0:
                        sc = min(100.0, sc + 4.0)
                        if not via.startswith("exact"):
                            via = f"fts5_trigram+{via}"

                    if sc > best_score:
                        best_score = sc
                        best_via = via

            if best_score >= score_cutoff:
                scored.append(
                    EntityCandidate(
                        chem_id=cid,
                        cas_no=row["cas_no"],
                        canonical_name=row["canonical_name"],
                        iupac_name=row["iupac_name"],
                        molecular_formula=row["molecular_formula"],
                        thai_standard_name=row["thai_standard_name"],
                        allowed_units=row["allowed_units"],
                        gov_standard_limit=row["gov_standard_limit"],
                        match_score=round(best_score, 2),
                        matched_via=best_via,
                    )
                )

        scored.sort(key=lambda item: item.match_score, reverse=True)
        return scored[:top_k]
