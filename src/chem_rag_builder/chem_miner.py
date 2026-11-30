"""Chemical entity extraction, CAS mod-10 validation, and equipment chemical-section filtering."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup, Tag

from rag_correction_plug.ingest.normalizer import (
    SUBSCRIPT_TRANS,
    THAI_TO_ARABIC_TRANS,
    load_custom_words,
    normalize_chem_thai_text,
)
from rag_correction_plug.ingest.parsers import parse_ocr_output
from rag_correction_plug.retriever.chem_lookup import (
    SEED_GLOSSARY_RECORDS,
    ChemicalEntityStore,
)

_UNICODE_DASHES_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_CAS_STRICT_RE = re.compile(r"^([1-9]\d{1,6})-(\d{2})-(\d)$")
_CAS_TEXT_RE = re.compile(
    r"(?<![A-Za-z0-9./-])"
    r"([1-9๑-๙][0-9๐-๙]{1,6})\s*[-–—−‐‑‒]\s*([0-9๐-๙]{2})\s*[-–—−‐‑‒]\s*([0-9๐-๙])"
    r"(?![A-Za-z0-9-])"
)
_CAS_LABELED_RAW_RE = re.compile(
    r"(?:CAS(?:\s*(?:No\.?|Number|RN|#))?)\s*[:=\-]?\s*([0-9๐-๙A-Za-z|]{2,8}\s*[-–—−‐‑‒]\s*[0-9๐-๙A-Za-z|]{2}\s*[-–—−‐‑‒]\s*[0-9๐-๙A-Za-z|])",
    re.IGNORECASE,
)

_SUB_HTML_RE = re.compile(r"<\s*(?:sub|sup)\s*>(.*?)</\s*(?:sub|sup)\s*>", re.IGNORECASE | re.DOTALL)
_LATEX_SUB_RE = re.compile(r"[_^]\{([^}]+)\}|[_^]([0-9A-Za-z+\-])")
_DOT_HYDRATE_RE = re.compile(r"\s*[•∙*·]\s*")

_VALID_ELEMENTS = frozenset(
    {
        "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
        "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
        "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
        "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
        "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
        "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
        "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
        "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
        "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
        "Pa", "U", "D",
    }
)
_NON_FORMULA_TOKENS = frozenset(
    {
        "LC", "MS", "HPLC", "UHPLC", "GC", "ICP", "OES", "AAS", "UV", "VIS", "IR", "FTIR",
        "NMR", "ELISA", "PCR", "SPE", "DAD", "PDA", "FLD", "RID", "ECD", "FID", "TCD",
        "AR", "ACS", "GR", "LR", "USP", "BP", "EP", "ISO", "IEC", "DLD", "TOR", "COA",
        "SDS", "MSDS", "SOP", "WI", "LOD", "LOQ", "IDL", "MDL", "MRL", "RSD", "CPU",
        "RAM", "SSD", "HDD", "UPS", "USB", "LAN", "PDF", "HTML", "JSON", "PH", "PH2",
        "MW", "FW", "AMU", "NM", "KHZ", "MHZ", "GHZ", "VAC", "HZ", "RPM", "BAR", "PSI",
        "C18", "C8", "C4", "C30", "MS2", "Q1", "Q3", "NO1", "NO2",
        "IP30", "ISO9001", "ISO13485", "ISO17025", "BNC", "PP", "PSDVB", "PEEK", "PTFE",
        "NH2", "CH2", "HPLC", "UHPLC", "ELSD", "UV", "NIR", "TOF", "MCP", "BSA", "AMPA",
        "PVC", "LDPE", "HDPE", "PVDF", "GL45", "S61", "CE",
    }
)
_SPEC_CODE_RE = re.compile(r"^(?:[CGT]\d{2,4}(?:[-/]\d{2,4})?|\d{2}-\d{2,4})$", re.IGNORECASE)
_CODE_FORMULA_PREFIX_RE = re.compile(r"^(?:ISO|IEC|IP|GL|ASTM|ATCC|NCTC|EN|JIS|DIN|USP)\d+", re.IGNORECASE)
_ALL_CAPS_INORGANIC_FORMULAS = frozenset(
    {"KOH", "KCN", "KSCN", "KI", "KF", "HF", "HCOOH", "HCN", "HOCN", "HNCO", "HOOH"}
)

_GRADE_PATTERNS = [
    r"LC[\s/\-]?MS[\s/\-]?MS\s+grade",
    r"LC[\s/\-]?MS\s+grade",
    r"UHPLC[\s/\-]?MS\s+grade",
    r"HPLC\s+grade",
    r"GC[\s/\-]?MS\s+grade",
    r"GC\s+grade",
    r"ICP[\s/\-]?MS\s+grade",
    r"ICP\s+grade",
    r"Trace\s*metal\s+grade",
    r"ACS\s+(?:reagent\s+)?grade",
    r"AR\s+grade",
    r"Analytical\s+(?:reagent\s+)?grade",
    r"Reagent\s+grade",
    r"Molecular\s+biology\s+grade",
    r"Spectroscopy\s+grade",
    r"Gradient\s+grade",
    r"Certified\s+Reference\s+Material",
    r"Reference\s+standard",
    r"Primary\s+standard",
    r"Internal\s+standard",
    r"USP\s+grade",
]
_GRADE_RE = re.compile(r"\b(" + "|".join(_GRADE_PATTERNS) + r")\b", re.IGNORECASE)

_THAI_UNIT_MAP = [
    (re.compile(r"มิลลิลิตร\s*/\s*ขวด"), "mL/bottle"),
    (re.compile(r"ลิตร\s*/\s*ขวด"), "L/bottle"),
    (re.compile(r"มิลลิกรัม\s*/\s*(?:ขวด|หลอด|ไวอัล)"), "mg/bottle"),
    (re.compile(r"กิโลกรัม\s*/\s*ขวด"), "kg/bottle"),
    (re.compile(r"กรัม\s*/\s*(?:ขวด|กระปุก)"), "g/bottle"),
    (re.compile(r"กรัม\s*/\s*โมล"), "g/mol"),
    (re.compile(r"ไมโครกรัม\s*/\s*กิโลกรัม"), "µg/kg"),
    (re.compile(r"ไมโครกรัม\s*/\s*ลิตร"), "µg/L"),
    (re.compile(r"มิลลิกรัม\s*/\s*กิโลกรัม"), "mg/kg"),
    (re.compile(r"มิลลิกรัม\s*/\s*ลิตร"), "mg/L"),
]

_UNIT_PATTERNS = [
    r"(?<![A-Za-z])(?:µg|ug|mg|ng|pg|kg|g|mL|ml|µL|uL|L)\s*/\s*(?:L|mL|ml|kg|g|bottle|vial|ampoule|tube|pack|100g|mol)\b",
    r"\b(?:g/mol|kg/mol|mmol/L|µmol/L|mol/L|mol/l|ppm|ppb|ppt|cfu/g|cfu/mL|mS/cm|µS/cm|°C)\b",
    r"(?<![A-Za-z])(?:µg|mg|ng|pg|mL|µL|kg)\b",
    r"(?<=\d\s)(?:g|L)\b",
    r"%",
]
_UNIT_RE = re.compile("|".join(_UNIT_PATTERNS))

_THAI_CHEM_NAME_MAP: dict[str, str] = {
    "methanol": "เมทานอล",
    "ethanol": "เอทานอล",
    "acetonitrile": "อะซิโตไนไตรล์",
    "formic acid": "กรดฟอร์มิก",
    "acetic acid": "กรดอะซิติก",
    "sulfuric acid": "กรดซัลฟิวริก",
    "hydrochloric acid": "กรดไฮโดรคลอริก",
    "nitric acid": "กรดไนตริก",
    "phosphoric acid": "กรดฟอสฟอริก",
    "ammonium acetate": "แอมโมเนียมอะซิเตต",
    "ammonium formate": "แอมโมเนียมฟอร์เมต",
    "ammonium hydroxide": "แอมโมเนียมไฮดรอกไซด์",
    "ammonia solution": "สารละลายแอมโมเนีย",
    "sodium hydroxide": "โซเดียมไฮดรอกไซด์",
    "sodium chloride": "โซเดียมคลอไรด์",
    "potassium chloride": "โพแทสเซียมคลอไรด์",
    "ethyl acetate": "เอทิลอะซิเตต",
    "diethyl ether": "ไดเอทิลอีเทอร์",
    "dimethyl sulfoxide": "ไดเมทิลซัลฟอกไซด์",
    "hexane": "เฮกเซน",
    "n-hexane": "เอ็น-เฮกเซน",
    "dichloromethane": "ไดคลอโรมีเทน",
    "chloroform": "คลอโรฟอร์ม",
    "acetone": "อะซิโตน",
    "isopropanol": "ไอโซโพรพานอล",
    "2-propanol": "2-โพรพานอล",
    "chloramphenicol": "คลอแรมเฟนิคอล",
    "enrofloxacin": "เอนโรฟลอกซาซิน",
    "ciprofloxacin": "ซิโพรฟลอกซาซิน",
    "sulfamethazine": "ซัลฟาเมทาซีน",
    "oxytetracycline": "ออกซีเตตราไซคลิน",
    "tetracycline": "เตตราไซคลิน",
    "chlortetracycline": "คลอร์เตตราไซคลิน",
    "doxycycline": "ด็อกซีไซคลิน",
    "florfenicol": "ฟลอร์เฟนิคอล",
    "thiamphenicol": "ไทแอมเฟนิคอล",
    "melamine": "เมลามีน",
    "formaldehyde": "ฟอร์มาลดีไฮด์",
    "aflatoxin": "อะฟลาทอกซิน",
    "ochratoxin": "ออกราทอกซิน",
    "sodium hydrosulfite": "โซเดียมไฮโดรซัลไฟต์",
}

# Chemical/analytical signals for relevance scoring & section filtering
_CHEM_SIGNAL_RE = re.compile(
    r"(?:"
    r"\bCAS(?:\s*No\.?)?|\b[1-9]\d{1,6}-\d{2}-\d\b"
    r"|LC[\s/\-]?MS(?:/MS)?|UHPLC|HPLC|GC[\s/\-]?MS(?:/MS)?|GC-FID|GC-ECD|ICP-MS|ICP-OES|AAS|UV-Vis|FTIR|NIR|NMR|ELISA|qPCR|RT-PCR|MALDI-TOF"
    r"|High-Performance\s+Liquid\s+Chromatography|Refractive\s+Index\s+Detector|Triple\s*Quadrupole|Orbitrap|QTOF|Spectrophotometer|Chromatograph|Mass\s*Spectromet|Titrat|Karl\s*Fischer|Kjeldahl|Microwave\s*Digestion|Nitrogen\s*Evaporator|Solid\s*Phase\s*Extraction|\bSPE\b|QuEChERS|Amalgamator|Cryoscope"
    r"|\b(?:analyte|reagent|solvent|buffer|eluent|mobile\s*phase|stationary\s*phase|column|guard\s*column|immunoaffinity|Florisil|C18|ODS-3|HILIC|Fused-Core|capillary|detector|wavelength|m/z|MRM|ESI|APCI|nebulizer|plasma|autosampler|degasser|gradient|flow\s*rate|retention\s*time|tuning\s*solution|UHP|derivatization)\b"
    r"|\b(?:LOD|LOQ|IDL|MDL|MRL|RSD|%RSD|linearity|recovery|sensitivity|specificity|cross-reactivity|immunoassay|radioreceptor|assay|purity|AR\s*grade|HPLC\s*grade|LC[\s/\-]?MS\s*grade|ACS\s*grade|reference\s*standard|internal\s*standard|CRM|calibration|pH|conductivity|dissolved\s*oxygen)\b"
    r"|\b(?:alkaline\s+phosphatase|enzyme|inorganic\s+salt|metal\s+oxide|catalyst)\b"
    r"|Chloramphenicol|Nitrofuran|AMOZ|AOZ|AHD|SEM|Enrofloxacin|Ciprofloxacin|Fluoroquinolone|Sulfonamide|Sulfamethazine|Tetracycline|Oxytetracycline|Beta-agonist|Beta-lactam|Clenbuterol|Salbutamol|Ractopamine|Colistin|Corticosteroid|Ivermectin|Carazolol|Promazine|Aflatoxin|Ochratoxin|Melamine|Malachite\s*Green|Formaldehyde|Florfenicol|Thiamphenicol|PCBs|PCDDF|Dioxin|subtilisin|bromide|ethoxylated|detergent|stock\s+solution|sheath\s+liquid"
    r"|โครมาโทกราฟี|สเปกโทรโฟโตมิเตอร์|แมสสเปกโตรเมตรี|มัลดิทอฟ|อะตอมมิกแอบซอร์พชัน|อินดักทีฟลีคัปเปิลพลาสมา|เอนไซม์"
    r"|สารเคมี|สารละลายมาตรฐาน|สารละลาย|น้ำยาอ้างอิง|ตัวทำละลาย|สารประกอบ|ปรอท|สารตกค้าง|สารต้านจุลชีพ|ยาปฏิชีวนะ|โลหะหนัก|สารพิษจากเชื้อรา|กรดอะมิโน|อนุพันธ์|กรด|ด่าง|บัฟเฟอร์|คอลัมน์|ตัวตรวจวัด|ความยาวคลื่น|ดูดกลืนแสง|ความเป็นกรด[\-\s]*ด่าง|ค่าการนำไฟฟ้า|ขีดจำกัดการตรวจวัด|ค่าความเที่ยง|ค่าความแม่น|เปอร์เซ็นต์การคืนกลับ|น้ำหนักโมเลกุล|สูตรทางเคมี|ความบริสุทธิ์|ความเข้มข้น|มิลลิองศาฮอร์เวท|ระเหยยาก"
    r")",
    re.IGNORECASE,
)

_BOILERPLATE_HEADING_RE = re.compile(
    r"(?:"
    r"การรับประกัน|ระยะเวลารับประกัน|เงื่อนไขการรับประกัน|การส่งมอบ|กำหนดส่งมอบ|สถานที่ส่งมอบ|ค่าปรับ|การจ่ายเงิน|งวดการชำระ"
    r"|คุณสมบัติผู้ยื่น|ผู้เสนอราคา|เอกสารประกอบ|แคตตาล็อก|ตัวแทนจำหน่าย|หนังสือแต่งตั้ง|ราคากลาง|วงเงินงบประมาณ|ประกวดราคา|e-bidding"
    r"|การตรวจรับ|เงื่อนไขอื่น|บทลงโทษ|ข้อตกลง|นโยบายความมั่นคง|PDPA|คุ้มครองข้อมูลส่วนบุคคล|ไซเบอร์"
    r"|คอมพิวเตอร์|เครื่องพิมพ์|เครื่องสำรองไฟ|โต๊ะวางเครื่อง|เฟอร์นิเจอร์|ระบบไฟฟ้า"
    r"|warranty|delivery|payment|penalty|bidder|eligibility|authorization|furniture|computer|workstation|printer|UPS|monitor|keyboard|mouse"
    r")",
    re.IGNORECASE,
)

_BOILERPLATE_LINE_RE = re.compile(
    r"(?:"
    r"รับประกัน(?:คุณภาพ|ความชำรุด|การใช้งาน)?|warranty\s*(?:period)?"
    r"|กำหนดส่งมอบ|ส่งมอบ(?:ภายใน|ณ|.*สถานที่ที่กรมปศุสัตว์กำหนด)|ค่าปรับ|งวดที่\s*\d+|การชำระเงิน|คุณสมบัติผู้ยื่นข้อเสนอ|แคตตาล็อก(?:ฉบับจริง)?"
    r"|หนังสือแต่งตั้งตัวแทน|หนังสือรับรอง|ผู้เสนอราคาต้อง|คณะกรรมการพิจารณา|e-bidding|ราคากลาง|ตัวแทนจำหน่ายที่ได้รับการแต่งตั้ง"
    r"|คอมพิวเตอร์|Intel\s*Core|RAM\s*(?:ไม่น้อยกว่า|ขนาดไม่น้อยกว่า|>=)?\s*\d+\s*GB|SSD|Hard\s*disk|จอภาพ|Monitor\s*\d+\s*นิ้ว|Keyboard|Mouse|Printer|เครื่องพิมพ์|อิงค์เจ็ท|UPS|เครื่องสำรองไฟ|Windows\s*\d+|Microsoft\s*Office"
    r"|โต๊ะวางเครื่อง|เก้าอี้|ขนาด\s*\(กว้าง|น้ำหนักเครื่อง|ใช้กับไฟฟ้า\s*220|ระบบไฟฟ้า|220-240\s*(?:V|volt)|50-60\s*(?:Hz|hertz)|เบรกเกอร์|ปลั๊กพ่วง|ปลั๊กไฟ"
    r"|คู่มือการใช้งานและบำรุงรักษา|flash\s*drive|บริการหลังการขาย|จัดหาอะไหล่|ฝึกอบรมการใช้งาน"
    r"|เป็นของใหม่ที่ไม่เคยผ่านการใช้งาน|สินค้าที่ผ่านการดัดแปลง|เป็นสินค้าที่มีจำหน่ายทั่วไป|(?:โรงงาน|บริษัทผู้ผลิต).*?ได้รับการรับรองมาตรฐาน\s*ISO\s*(?:9001|13485)|สาธิตการใช้"
    r"|(?:Installation\s+Qualification|Operation(?:al)?\s+Qualification|Preventive\s+maintenance|\bIQ\b.*\bOQ\b)"
    r"|แก้ไข\s*หรือพัฒนา\s*software|พัฒนา\s*software\s*ที่ควบคุม"
    r"|ขออนุมัติใช้สำหรับปีงบประมาณ|^\(?(?:ลงชื่อ|ลงนาม)\)?|\[ลายมือชื่อ\]|^\(ลายเซ็น\)|^\(ตัวบรรจง\)$|^[._]{5,}"
    r"|ผู้อำนวยการสำนักตรวจสอบคุณภาพสินค้าปศุสัตว์|ประธานอนุกรรมการ|อนุกรรมการ(?:และเลขานุการ|และผู้ช่วยเลขานุการ)?|ประธานกรรมการ|รองประธานกรรมการ|กรรมการและเลขานุการ"
    r")",
    re.IGNORECASE,
)

_SIGNATURE_NAME_LINE_RE = re.compile(r"^\((?:นาย|นาง|นางสาว|ดร\.|ผศ\.)[^()]{2,60}\)$")
_PAGE_FOOTER_LINE_RE = re.compile(r"(?:^หน้า\s*\d+\s*/\s*\d+$|\sหน้า\s*\d+\s*/\s*\d+\s*$)")


@dataclass
class CasValidationResult:
    """Result of mathematical CAS Registry Number mod-10 validation."""

    raw: str
    normalized: str
    is_valid: bool
    reason: str


@dataclass
class CasValidationStats:
    """Aggregated CAS check-digit audit statistics across mined documents."""

    total_candidates: int = 0
    valid_count: int = 0
    invalid_count: int = 0
    invalid_samples: list[dict[str, str]] = field(default_factory=list)

    def merge(self, other: "CasValidationStats") -> None:
        self.total_candidates += other.total_candidates
        self.valid_count += other.valid_count
        self.invalid_count += other.invalid_count
        for sample in other.invalid_samples:
            if len(self.invalid_samples) < 100:
                self.invalid_samples.append(sample)


@dataclass
class ChemicalSectionResult:
    """Filtered chemical-focused Markdown output for multi-section equipment/kit specs."""

    is_chemical_relevant: bool
    relevance_score: float
    kept_sections: int
    stripped_sections: int
    markdown: str
    detected_topics: list[str] = field(default_factory=list)


def _clean_cas_text(cas_str: str) -> str:
    txt = unicodedata.normalize("NFC", cas_str or "").strip()
    txt = txt.translate(THAI_TO_ARABIC_TRANS).translate(SUBSCRIPT_TRANS)
    txt = _UNICODE_DASHES_RE.sub("-", txt)
    txt = re.sub(r"^(?:CAS(?:\s*(?:No\.?|Number|RN|#))?)\s*[:=\-]?\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*-\s*", "-", txt)
    txt = txt.strip("()[]{}.,;: \t\n\r")
    return txt


def validate_cas_number(cas_str: str) -> CasValidationResult:
    """Validate a CAS Registry Number mathematically using its mod-10 check digit."""
    cleaned = _clean_cas_text(cas_str)
    m = _CAS_STRICT_RE.match(cleaned)
    if not m:
        return CasValidationResult(raw=cas_str, normalized=cleaned, is_valid=False, reason="invalid_format")

    g1, g2, g3 = m.groups()
    body = g1 + g2
    check_digit = int(g3)
    weighted_sum = sum(weight * int(ch) for weight, ch in enumerate(reversed(body), start=1))
    expected = weighted_sum % 10
    canonical = f"{g1}-{g2}-{g3}"
    if expected != check_digit:
        return CasValidationResult(
            raw=cas_str,
            normalized=canonical,
            is_valid=False,
            reason=f"checksum_mismatch(expected={expected},got={check_digit})",
        )
    return CasValidationResult(raw=cas_str, normalized=canonical, is_valid=True, reason="valid")


def is_valid_cas(cas_str: str) -> bool:
    """Return True iff `cas_str` matches CAS syntax and passes the mod-10 check digit."""
    return validate_cas_number(cas_str).is_valid


def extract_cas_candidates(text: str) -> list[CasValidationResult]:
    """Extract and validate all CAS candidates from text, flagging invalid checksums."""
    if not text:
        return []
    seen_raw: set[str] = set()
    results: list[CasValidationResult] = []

    for m in _CAS_TEXT_RE.finditer(text):
        raw_tok = m.group(0).strip()
        res = validate_cas_number(raw_tok)
        key = res.normalized or raw_tok
        if key not in seen_raw:
            seen_raw.add(key)
            results.append(res)

    for m in _CAS_LABELED_RAW_RE.finditer(text):
        raw_tok = m.group(1).strip()
        res = validate_cas_number(raw_tok)
        key = res.normalized or raw_tok
        if key not in seen_raw:
            seen_raw.add(key)
            results.append(res)

    return results


def normalize_molecular_formula(raw_formula: str) -> str:
    """Normalize HTML/LaTeX/Unicode subscripts & hydrate dots into canonical ASCII formula."""
    if not raw_formula:
        return ""
    s = unicodedata.normalize("NFC", raw_formula).strip()
    s = s.replace("$", "")
    s = re.sub(r"\\(?:cdot|bullet|times)\b", "·", s)
    # Unwrap LaTeX \text{...}, \mathrm{...}, \mathbf{...}, \ce{...}
    for _ in range(4):
        updated = re.sub(r"\\(?:text|mathrm|mathbf|mathit|ce)\s*\{([^{}]*)\}", r"\1", s)
        if updated == s:
            break
        s = updated
    s = _SUB_HTML_RE.sub(r"\1", s)
    s = BeautifulSoup(s, "lxml").get_text("", strip=True) if "<" in s and ">" in s else s
    s = _LATEX_SUB_RE.sub(lambda m: m.group(1) or m.group(2), s)
    s = s.replace("⁺", "+").replace("⁻", "-")
    s = s.translate(SUBSCRIPT_TRANS).translate(THAI_TO_ARABIC_TRANS)
    s = _DOT_HYDRATE_RE.sub("·", s)
    # Collapse OCR spaces inside formulas like "H 2 SO 4" or "CH 3 OH"
    s = re.sub(r"(?<=[A-Za-z\)])\s+(?=\d)", "", s)
    s = re.sub(r"(?<=\d)\s+(?=[A-Z\(])", "", s)
    s = s.strip(" ,;:\"'[]{}")
    if s.startswith("(") and s.endswith(")") and s.count("(") == 1 and s.count(")") == 1:
        s = s[1:-1]
    return s


def is_plausible_formula(candidate: str) -> bool:
    """Verify a normalized candidate string is a valid chemical formula, not a code/unit."""
    norm = normalize_molecular_formula(candidate)
    if not norm or len(norm) < 2 or len(norm) > 64:
        return False
    upper = norm.upper()
    if upper in _NON_FORMULA_TOKENS or _SPEC_CODE_RE.match(norm) or _CODE_FORMULA_PREFIX_RE.match(norm):
        return False
    if "/" in norm or "%" in norm or "=" in norm:
        return False
    if not re.match(r"^(?:[A-Z][a-z]?\d*|\([A-Za-z0-9]+\)\d*|·\d*[A-Za-z0-9]+)+[0-9]*[+-]?$", norm):
        return False
    # Reject all-uppercase acronyms without digits/charges (like BNC, PP, PSDVB, PTFE)
    if not (any(c.islower() or c.isdigit() or c in "+-·" for c in norm) or norm in _ALL_CAPS_INORGANIC_FORMULAS):
        return False

    # Tokenize element symbols across hydrate parts
    parts = norm.rstrip("+-0123456789") if norm.endswith(("+", "-")) else norm
    elems = re.findall(r"[A-Z][a-z]?", parts)
    if not elems:
        return False
    if any(el not in _VALID_ELEMENTS for el in elems):
        return False
    if "D" in elems and not ("C" in elems and re.search(r"D\d", norm)):
        return False
    has_digit = bool(re.search(r"\d", norm))
    has_charge = norm.endswith(("+", "-"))
    # Require >=2 elements OR an explicit stoichiometry digit / ion charge (avoids single letters like "C", "N")
    if len(elems) == 1 and not (has_digit or has_charge):
        return False
    # Reject single-element + digit patterns like C18, C8, B1, D3
    if len(elems) == 1 and elems[0] in {"C", "B", "D", "K", "G", "T", "S"} and has_digit:
        return False
    return True


def _strip_latex_prose(text: str) -> str:
    """Strip inline LaTeX math formatting (`$...$`, `\\text{...}`, `\\%`) into readable text."""
    s = re.sub(r"\$?\\begin\{array\}.*?\\end\{array\}\$?", " ", text or "", flags=re.DOTALL)
    s = re.sub(r"\\(?:cdot|bullet|times)\b", "·", s)
    s = (
        s.replace(r"\%", "%")
        .replace(r"\geq", ">=")
        .replace(r"\ge", ">=")
        .replace(r"\leq", "<=")
        .replace(r"\le", "<=")
        .replace(r"\pm", "±")
    )
    s = re.sub(r"\\Delta\b\s*", "Δ", s)
    s = re.sub(r"\\alpha\b\s*", "α", s)
    s = re.sub(r"\\beta\b\s*", "β", s)
    s = re.sub(r"\\gamma\b\s*", "γ", s)
    s = re.sub(r"\\delta\b\s*", "δ", s)
    s = re.sub(r"\\mu\b\s*", "µ", s)
    s = re.sub(r"\^\s*\\circ\s*(?:\\text\{\s*C\s*\}|C)", "°C", s)
    for _ in range(4):
        updated = re.sub(r"\\(?:text|mathrm|mathbf|mathit|ce)\s*\{([^{}]*)\}", r"\1", s)
        if updated == s:
            break
        s = updated
    for _ in range(4):
        updated = _LATEX_SUB_RE.sub(lambda m: m.group(1) or m.group(2), s)
        if updated == s:
            break
        s = updated
    s = s.replace("$", "").replace("{", "").replace("}", "")
    return s


def _extract_formulas(text: str) -> list[str]:
    """Find normalized plausible molecular formulas in a snippet."""
    found: list[str] = []
    # Drop LaTeX signature arrays and normalize "CAS NO." wording before formula extraction
    clean_src = re.sub(r"\$?\\begin\{array\}.*?\\end\{array\}\$?", " ", text, flags=re.DOTALL)
    clean_src = re.sub(r"\bCAS\s+NO\.?", "CAS No.", clean_src)

    # 1. LaTeX math spans e.g. $\text{CH}_3\text{CN}$ or $\text{K}_2\text{SO}_4 : \text{CuSO}_4 \cdot 5\text{H}_2\text{O}$
    for math_span in re.findall(r"\$([^$\n]{2,120})\$", clean_src):
        for sub_span in re.split(r"[,:;+]", math_span):
            norm = normalize_molecular_formula(sub_span)
            if is_plausible_formula(norm) and norm not in found:
                found.append(norm)

    # 2. Explicit formula labels
    labeled = re.findall(
        r"(?:สูตร(?:โครงสร้าง)?(?:ทาง)?เคมี(?:คือ)?|สูตรโมเลกุล(?:คือ)?|(?:Chemical|Molecular|Structural)?\s*Formula(?:\s+is)?)\s*[:=\-]?\s*([^\n,;]{2,90})",
        clean_src,
        flags=re.IGNORECASE,
    )
    for raw in labeled:
        chunk = re.split(r"(?:\bCAS\b|[ก-๛])", raw)[0].strip()
        norm = normalize_molecular_formula(chunk)
        if is_plausible_formula(norm) and norm not in found:
            found.append(norm)

    # 3. Inline formula tokens (unwrap LaTeX sub/text first so CuSO_4 isn't sheared to CuSO)
    cleaned = _strip_latex_prose(clean_src)
    cleaned = _SUB_HTML_RE.sub(r"\1", cleaned)
    cleaned = _LATEX_SUB_RE.sub(lambda m: m.group(1) or m.group(2), cleaned)
    cleaned = cleaned.translate(SUBSCRIPT_TRANS)
    for tok in re.findall(r"(?:\([A-Za-z0-9]+\)\d*[A-Za-z0-9()·•*⁺⁻+-]*|\b[A-Z][A-Za-z0-9()·•*⁺⁻+-]{1,40})", cleaned):
        norm = normalize_molecular_formula(tok)
        if is_plausible_formula(norm) and norm not in found:
            found.append(norm)
    return found


def _extract_units(text: str) -> list[str]:
    """Extract normalized analytical & packaging units from text."""
    norm = normalize_chem_thai_text(_strip_latex_prose(text), preserve_thai_digits=False)
    units: list[str] = []
    for pat, std_unit in _THAI_UNIT_MAP:
        if pat.search(norm) and std_unit not in units:
            units.append(std_unit)
    if ("เปอร์เซ็นต์" in norm or "ร้อยละ" in norm) and "%" not in units:
        units.append("%")
    for m in _UNIT_RE.finditer(norm):
        u = re.sub(r"\s+", "", m.group(0))
        u = u.replace("ug", "µg").replace("uL", "µL").replace("ml", "mL")
        if u and u not in units:
            units.append(u)
    return units


def _extract_grades(text: str) -> list[str]:
    norm = normalize_chem_thai_text(_strip_latex_prose(text), preserve_thai_digits=False)
    grades: list[str] = []
    seen_low: set[str] = set()
    for m in _GRADE_RE.finditer(norm):
        g = re.sub(r"\s+", " ", m.group(1)).strip()
        canonical_key = g.lower().replace("/", "-")
        if canonical_key not in seen_low:
            seen_low.add(canonical_key)
            grades.append(g)
    return grades


def _extract_gov_limits(text: str) -> str:
    """Extract purity, assay %, grade, MW, impurity limits, LOD/LOQ/MRL, and packaging limits."""
    norm = normalize_chem_thai_text(_strip_latex_prose(text), preserve_thai_digits=False)
    norm_pct = re.sub(r"\s*(?:เปอร์เซ็นต์|ร้อยละ)", "%", norm)
    parts: list[str] = []

    grades = _extract_grades(norm_pct)
    if grades:
        parts.append(", ".join(grades))

    mw_matches = re.findall(
        r"(?:น้ำหนักโมเลกุล|Molecular\s*Weight|M\.?\s*W\.?)\s*(?:อยู่ในช่วง)?\s*[:=\-]?\s*([0-9]+(?:\.[0-9]+)?(?:\s*[-–~]\s*[0-9]+(?:\.[0-9]+)?)?\s*(?:g/mol|กรัม/โมล|Da)?)",
        norm_pct,
        flags=re.IGNORECASE,
    )
    for mw in mw_matches[:2]:
        mw_clean = mw.strip().replace("กรัม/โมล", "g/mol")
        if mw_clean and f"MW {mw_clean}" not in parts:
            parts.append(f"MW {mw_clean}")

    purity_matches = re.findall(
        r"(?:Purity|Assay|ความบริสุทธิ์(?:\s*\(Assay\))?|ความเข้มข้น)\s*[:=\-]?\s*(?:ไม่น้อยกว่า|ไม่ต่ำกว่า|>=|≥|>|min\.?)?\s*([0-9]+(?:\.[0-9]+)?\s*(?:[-–~]\s*[0-9]+(?:\.[0-9]+)?)?\s*%)",
        norm_pct,
        flags=re.IGNORECASE,
    )
    for p in purity_matches[:3]:
        p_clean = re.sub(r"\s+", "", p)
        entry = f"purity >= {p_clean}" if ">=" not in p and "-" not in p else f"purity {p_clean}"
        if entry not in parts:
            parts.append(entry)

    # Generic percentage limits like ">= 99.9%" when not already captured (avoid matching water >= 90%)
    if not purity_matches:
        for m in re.finditer(r"(?:>=|≥|ไม่น้อยกว่า|min\.?)\s*([89]\d(?:\.\d+)?|100(?:\.0+)?)\s*%", norm_pct, flags=re.IGNORECASE):
            ctx_before = norm_pct[max(0, m.start() - 25) : m.start()]
            if re.search(r"(?:Water|ปริมาณน้ำ|Moisture|ความชื้น)", ctx_before, re.IGNORECASE):
                continue
            entry = f"purity >= {m.group(1)}%"
            if entry not in parts:
                parts.append(entry)
                break

    # pH buffer limits e.g. "pH อยู่ในช่วง 10.01 ± 0.02"
    m_ph = re.search(r"\bpH\s*(?:อยู่ในช่วง)?\s*([0-9]+(?:\.[0-9]+)?\s*(?:±\s*[0-9]+(?:\.[0-9]+)?)?)", norm_pct)
    if m_ph:
        ph_val = re.sub(r"\s+", " ", m_ph.group(1)).strip()
        parts.append(f"pH {ph_val}")

    # Trace impurities / water content
    m_w_min = re.search(r"(?:Water|ปริมาณน้ำ|Moisture|ความชื้น)\s*(?:content)?\s*[:=\-]?\s*(?:ไม่น้อยกว่า|>=|≥|min\.?)\s*([0-9]+(?:\.[0-9]+)?\s*%)", norm_pct, flags=re.IGNORECASE)
    if m_w_min:
        parts.append(f"water >= {m_w_min.group(1).replace(' ', '')}")
    for label, pat in [
        ("water", r"(?:Water|ปริมาณน้ำ|Moisture|ความชื้น)\s*(?:content)?\s*[:=\-]?\s*(?:ไม่เกิน|<=|≤|max\.?)?\s*([0-9]+(?:\.[0-9]+)?\s*%)"),
        ("evaporation residue", r"(?:Evaporation\s*residue|สารตกค้าง(?:หลัง(?:จาก)?(?:การ)?)?ระเหย(?:แห้ง)?)\s*[:=\-]?\s*(?:ไม่เกิน|<=|≤|max\.?)?\s*([0-9]+(?:\.[0-9]+)?\s*%)"),
    ]:
        if label == "water" and m_w_min:
            continue
        m = re.search(pat, norm_pct, flags=re.IGNORECASE)
        if m:
            parts.append(f"{label} <= {m.group(1).replace(' ', '')}")

    for m_imp in re.finditer(
        r"\b([A-Z][a-z]+(?:\s*\([A-Z][a-z]?\))?)\s*(?:ไม่เกิน|<=|≤)?\s*(0\.\d+\s*%)",
        norm_pct,
    ):
        lbl = m_imp.group(1).strip()
        if lbl.lower() in {"anhydrous", "assay", "purity", "water", "residue"}:
            continue
        entry = f"{lbl} <= {m_imp.group(2).replace(' ', '')}"
        if entry not in parts and len(parts) < 10:
            parts.append(entry)

    # Analytical detection limits (LOD / LOQ / MRL / Cutoff)
    for m in re.finditer(
        r"\b(LOD|LOQ|MDL|IDL|MRL|Cutoff)\s*[:=\-]?\s*(<=|>=|<|>|≤|≥)?\s*([0-9]+(?:\.[0-9]+)?\s*(?:µg/kg|µg/L|mg/kg|mg/L|ng/mL|pg/mL|ppb|ppm|%))",
        norm_pct,
        flags=re.IGNORECASE,
    ):
        op = (m.group(2) or "<=").replace("≤", "<=").replace("≥", ">=")
        val = f"{m.group(1).upper()} {op} {m.group(3)}"
        if val not in parts:
            parts.append(val)

    # Packaging limits
    pkg_matches = re.findall(
        r"(?:ขนาดบรรจุ|การบรรจุ|Packaging|Pack\s*size)\s*[:=\-]?\s*([^\n;|]{2,60})",
        norm_pct,
        flags=re.IGNORECASE,
    )
    for pkg in pkg_matches[:2]:
        pkg_clean = pkg.strip(" .:-")
        if pkg_clean:
            parts.append(f"pack: {pkg_clean}")
    if not pkg_matches:
        pkg_inline = re.findall(
            r"\b\d+(?:\.\d+)?\s*(?:L/bottle|mL/bottle|g/bottle|kg/bottle|mg/bottle|ลิตร/ขวด|มิลลิลิตร/ขวด|กรัม/ขวด|กิโลกรัม/ขวด|มิลลิกรัม/ขวด|tests?/kit)",
            norm_pct,
            flags=re.IGNORECASE,
        )
        for p in pkg_inline[:2]:
            parts.append(f"pack: {p.strip()}")

    return "; ".join(parts) if parts else "DLD analytical specification"


def _extract_spec_id(stem: str, text: str) -> str:
    """Resolve active DLD spec code (ignoring strikethrough codes like `~~C003/68~~`)."""
    clean_stem = unicodedata.normalize("NFC", stem).replace("%20", " ").strip()
    active_text = re.sub(r"~~.*?~~", " ", text)
    code_base = re.sub(r"[-_]\d{2}(?:-\d+)?$", "", clean_stem)
    matches = re.findall(
        rf"\b({re.escape(clean_stem)}(?:/[0-9๐-๙]{{2}}(?:-[0-9๐-๙]{{2}})?)?)\b",
        active_text,
        flags=re.IGNORECASE,
    )
    if not matches and code_base and code_base != clean_stem:
        matches = re.findall(
            rf"\b({re.escape(code_base)}(?:[-/][0-9๐-๙]{{2}}(?:-[0-9๐-๙]{{2}})?)?)\b",
            active_text,
            flags=re.IGNORECASE,
        )
    if matches:
        val = normalize_chem_thai_text(matches[-1], preserve_thai_digits=False)
        if val and val[0].islower() and clean_stem and clean_stem[0].isupper():
            val = val[0].upper() + val[1:]
        return val
    m2 = re.findall(r"\b([CGT]\d{2,4}(?:[-/]\d{2,4})?)\b", active_text)
    if m2 and clean_stem.upper().startswith(m2[-1][:3].upper()):
        return m2[-1]
    return clean_stem


def _canonical_collection_name(rel_collection: str) -> str:
    low = rel_collection.lower().replace("\\", "/")
    if "spec-c1" in low:
        return "spec-c1"
    if "spec-t" in low:
        return "spec-t"
    if "spec-g" in low:
        return "spec-g"
    if "downloads_science" in low or "khruphanth" in low:
        return "downloads_science"
    return rel_collection or "unknown"


def _strip_grade_suffix(name: str) -> str:
    cleaned = _GRADE_RE.sub("", name)
    cleaned = re.sub(r"[,;:\-\s]+$", "", cleaned)
    cleaned = re.sub(r"\(\s*\)", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _balance_parens(text: str) -> str:
    """Normalize unbalanced trailing/leading parentheses caused by upstream text truncation."""
    s = text.strip()
    while s.startswith("(") and s.endswith(")") and s.count("(") == 1 and s.count(")") == 1:
        s = s[1:-1].strip()
    if s.count("(") > s.count(")"):
        diff = s.count("(") - s.count(")")
        if s.endswith("("):
            s = s[:-1].rstrip(" ,;:-")
        elif diff == 1:
            s = f"{s})"
        else:
            s = re.sub(r"\([^()]*$", "", s).rstrip(" ,;:-")
    elif s.count(")") > s.count("("):
        while s.count(")") > s.count("(") and s.endswith(")"):
            s = s[:-1].rstrip(" ,;:-")
    return s


def _clean_chemical_name(raw: str) -> str:
    s = unicodedata.normalize("NFC", raw or "").strip()
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", s)
    s = BeautifulSoup(s, "lxml").get_text(" ", strip=True) if "<" in s and ">" in s else s
    s = _strip_latex_prose(s)
    s = re.sub(r"^#+\s*", "", s)
    s = re.sub(r"^(?:\d+\.\d+(?:\.\d+)*|\d+[.)])\s*", "", s)
    s = re.sub(
        r"^(?:ชื่อสารเคมี|ชื่อสามัญ|ชื่อรายการ|รายการที่\s*\d*|รายการ|คุณลักษณะเฉพาะ(?:ของ)?(?:วัสดุวิทยาศาสตร์)?|Chemical\s*Name|Reagent\s*Name|Item\s*Name|Product\s*Name)\s*[:=\-]?\s*",
        "",
        s,
        flags=re.IGNORECASE,
    )
    s = re.sub(r"\(\s*CAS(?:\s*(?:No\.?|Number|RN|#))?\s*[:=\-]?\s*[0-9๐-๙\-–—]+[^)]*\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\bCAS(?:\s*(?:No\.?|Number|RN|#))?\s*[:=\-]?\s*[0-9๐-๙\-–—]+.*$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip(" ,;:-.")
    return _balance_parens(s)


_NON_THAI_NAME_RE = re.compile(
    r"^(?:สำหรับ|เปอร์เซ็นต์|ร้อยละ|มิลลิลิตร|ลิตร|กรัม|กิโลกรัม|มิลลิกรัม|ไมโครกรัม|ขวด|หลอด|ซอง|กล่อง|ชุด|เกรด|ชนิด|แบบ|ขนาด|ความบริสุทธิ์|ครั้งที่|รายละเอียด|คุณลักษณะ|วัสดุวิทยาศาสตร์|กรมปศุสัตว์|สำนักตรวจสอบ|ของ|และ|หรือ|ที่|ใน|จาก|ยี่ห้อ)(?:\s|$)"
)


def _clean_thai_fragment(cand: str) -> str:
    """Trim generic Thai prepositions/brand markers from candidate Thai chemical spans."""
    s = re.sub(r"[\x00-\x1f\x7f]+", " ", (cand or ""))
    s = re.sub(r"\s+", " ", s.strip(" ,;:-."))
    s = re.sub(r"(?:\s+(?:สำหรับ.*|ยี่ห้อ.*|\d+))+$", "", s).strip()
    if not s or len(s) < 3 or s.startswith("สำหรับ") or s.endswith(("ยี่ห้อ", "ชนิด")) or _NON_THAI_NAME_RE.match(s):
        return ""
    if re.search(r"รายละเอียด|คุณลักษณะ|วัสดุวิทยาศาสตร์|กรมปศุสัตว์|สำนักตรวจสอบ", s):
        return ""
    if re.match(r"^(?:สารมาตรฐาน|สารละลายมาตรฐาน)$", s):
        return ""
    return s


def _extract_thai_and_english_names(raw_name: str, full_text: str) -> tuple[str, str]:
    """Split mixed Thai/English chemical names into `(canonical_english, thai_standard_name)`."""
    cleaned = _clean_chemical_name(raw_name)
    # Detect parenthetical Thai or English
    paren_thai = ""
    paren_eng = ""
    for m in re.finditer(r"\(([^()]{2,80})\)", cleaned):
        inner = m.group(1).strip()
        if re.search(r"[ก-๛]", inner) and not re.search(r"[A-Za-z]", inner):
            th_cand = _clean_thai_fragment(inner)
            if th_cand:
                paren_thai = th_cand
        elif re.search(r"[A-Za-z]{3,}", inner) and not re.search(r"[ก-๛]", inner):
            if not _GRADE_RE.search(inner) and not is_plausible_formula(inner):
                paren_eng = inner

    eng_only = re.sub(r"\([^()]*[ก-๛]+[^()]*\)", "", cleaned)
    eng_only = re.sub(r"[ก-๛]+", " ", eng_only)
    eng_only = re.sub(r"\s+", " ", eng_only).strip(" ,;:-")
    eng_only = _balance_parens(eng_only)
    base_eng = _strip_grade_suffix(eng_only) if eng_only else ""
    base_eng = re.sub(r"[\s,]+(?:\d+\.\d+|\d+\s*%)\s*$", "", base_eng).strip(" ,;:-")
    base_eng = _balance_parens(base_eng)
    if not re.search(r"[A-Za-z]{2,}", base_eng):
        base_eng = ""

    thai_only = paren_thai
    if not thai_only:
        for raw_span in re.findall(r"[ก-๛][ก-๛\-\s]{2,60}", cleaned):
            cand = _clean_thai_fragment(raw_span)
            if cand:
                thai_only = cand
                break

    canonical = base_eng or paren_eng or cleaned
    # Avoid replacing a descriptive Thai spec name with a bare brand word after `ยี่ห้อ`
    if re.search(rf"ยี่ห้อ\s+{re.escape(canonical)}\b", cleaned, re.IGNORECASE) and thai_only:
        canonical = cleaned

    base_lookup = canonical.split(",")[0].strip().lower() if canonical else ""
    if not thai_only and base_lookup:
        thai_only = _THAI_CHEM_NAME_MAP.get(canonical.lower()) or _THAI_CHEM_NAME_MAP.get(base_lookup, "")
    if not thai_only and full_text and base_lookup:
        for eng_k, th_v in _THAI_CHEM_NAME_MAP.items():
            if eng_k in (canonical.lower(), base_lookup) and th_v in full_text:
                thai_only = th_v
                break

    return canonical, thai_only


def _parse_html_tables(text: str) -> list[list[list[str]]]:
    """Parse HTML `<table>` elements into row/cell text matrices."""
    if "<table" not in text.lower():
        return []
    soup = BeautifulSoup(text, "lxml")
    tables: list[list[list[str]]] = []
    for tbl in soup.find_all("table"):
        rows: list[list[str]] = []
        for tr in tbl.find_all("tr"):
            cells = [
                re.sub(r"\s+", " ", cell.get_text(" ", strip=True))
                for cell in tr.find_all(["th", "td"], recursive=False)
            ]
            if any(cells):
                rows.append(cells)
        if rows:
            tables.append(rows)
    return tables


def _parse_markdown_tables(text: str) -> list[list[list[str]]]:
    """Parse Markdown pipe tables into row/cell text matrices."""
    tables: list[list[list[str]]] = []
    cur: list[list[str]] = []
    for line in text.splitlines():
        st = line.strip()
        if st.startswith("|") and st.endswith("|") and "|" in st[1:-1]:
            if re.match(r"^\|[\s:\-|]+\|$", st):
                continue
            cells = [c.strip() for c in st.strip("|").split("|")]
            cur.append(cells)
        else:
            if len(cur) >= 2:
                tables.append(cur)
            cur = []
    if len(cur) >= 2:
        tables.append(cur)
    return tables


def _is_kv_spec_table(rows: list[list[str]]) -> bool:
    """Detect whether a 2-column (or 3-column index/key/val) table is a single-chemical property table."""
    if not rows or len(rows[0]) > 3:
        return False
    kv_labels = re.compile(
        r"(?:CAS|Formula|สูตร|Molecular\s*Weight|น้ำหนักโมเลกุล|Purity|Assay|ความบริสุทธิ์|Grade|เกรด|Water|น้ำ|Residue|ตกค้าง|Packaging|ขนาดบรรจุ|Appearance|ลักษณะ)",
        re.IGNORECASE,
    )
    hits = 0
    for row in rows:
        head = " ".join(row[:2])
        if kv_labels.search(head):
            hits += 1
    return hits >= 2


def _extract_primary_doc_name(text: str, stem: str) -> str:
    """Locate the primary chemical/item name in a single-reagent spec document."""
    # 1. Explicit chemical/item name field
    for pat in [
        r"(?:ชื่อสารเคมี(?:\s*/\s*Chemical\s*Name)?|ชื่อสามัญ|Chemical\s*Name|Reagent\s*Name|Product\s*Name|Item\s*Name|ชื่อรายการ)\s*[:=\-]?\s*([^\n]{3,140})",
        r"^\s*1\.\s*(?:ชื่อสารเคมี|ชื่อรายการ|รายการ)\s*[:=\-]?\s*([^\n]{3,140})",
    ]:
        m = re.search(pat, text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            cand = _clean_chemical_name(m.group(1))
            if cand and not re.search(r"รายละเอียดคุณลักษณะเฉพาะ|สำนักตรวจสอบคุณภาพ", cand):
                return cand

    # 1b. Line immediately following `รายละเอียดคุณลักษณะเฉพาะ` (standard DLD spec header)
    lines_list = [ln.strip() for ln in text.splitlines()]
    for idx, ln in enumerate(lines_list):
        clean_ln = re.sub(r"^#+\s*", "", ln).strip()
        if re.match(r"^รายละเอียดคุณลักษณะเฉพาะ(?:\s*ของ.*)?$", clean_ln):
            for nxt in lines_list[idx + 1 : idx + 5]:
                nxt_clean = _clean_chemical_name(nxt)
                if (
                    nxt_clean
                    and len(nxt_clean) >= 3
                    and not re.match(r"^\d+\.", nxt)
                    and not _SPEC_CODE_RE.match(nxt_clean)
                    and not re.match(r"^[CGT]\d{2,4}(?:[-/]\d{2,4})?$", nxt_clean, re.IGNORECASE)
                ):
                    return nxt_clean

    # 2. Markdown headings that aren't boilerplate agency/title lines
    for line in text.splitlines():
        st = line.strip()
        if st.startswith("#"):
            hdr = _clean_chemical_name(st)
            if (
                hdr
                and len(hdr) >= 3
                and not re.match(r"^(?:รายละเอียด|คุณลักษณะเฉพาะ|สำนักตรวจสอบ|กรมปศุสัตว์|แบบ\s*บก|วัสดุวิทยาศาสตร์)", hdr)
                and hdr.lower() != stem.lower()
            ):
                return hdr

    # 3. Line immediately preceding or containing primary CAS / Formula
    for line in text.splitlines():
        clean_l = BeautifulSoup(line, "lxml").get_text(" ", strip=True) if "<" in line else line.strip()
        if not clean_l:
            continue
        if re.search(r"[A-Za-z]{3,}", clean_l) and (
            _GRADE_RE.search(clean_l) or _CAS_TEXT_RE.search(clean_l)
        ):
            cand = _clean_chemical_name(clean_l)
            if cand and len(cand) <= 120 and not re.match(r"^(?:CAS|Formula|Purity|Assay|MW)\b", cand, re.IGNORECASE):
                return cand

    return ""


def _extract_entities_from_multi_item_table(
    rows: list[list[str]],
    *,
    collection: str,
    spec_id: str,
    cas_stats: CasValidationStats,
) -> list[dict[str, Any]]:
    """Extract chemical records from multi-row reagent/analyte HTML or Markdown tables."""
    if len(rows) < 2:
        return []
    header = [h.lower() for h in rows[0]]

    def find_col(*keywords: str) -> int | None:
        for idx, col in enumerate(header):
            if any(kw in col for kw in keywords):
                return idx
        return None

    col_name = find_col("ชื่อ", "สารเคมี", "รายการ", "chemical", "reagent", "analyte", "compound", "parameter", "description", "item")
    col_cas = find_col("cas", "เลขทะเบียน")
    col_formula = find_col("formula", "สูตร")
    col_grade = find_col("grade", "เกรด", "คุณภาพ")
    col_purity = find_col("purity", "assay", "ความบริสุทธิ์", "ความเข้มข้น")
    col_mw = find_col("mw", "molecular weight", "น้ำหนักโมเลกุล")
    col_limit = find_col("limit", "mrl", "lod", "loq", "spec", "เกณฑ์", "มาตรฐาน", "คุณลักษณะ")
    col_pkg = find_col("unit", "pack", "ขนาดบรรจุ", "หน่วย", "ปริมาณ")

    extracted: list[dict[str, Any]] = []
    for row in rows[1:]:
        row_text = " | ".join(row)
        cas_results = extract_cas_candidates(row[col_cas] if col_cas is not None and col_cas < len(row) else row_text)
        valid_cas = "N/A"
        for cr in cas_results:
            cas_stats.total_candidates += 1
            if cr.is_valid:
                cas_stats.valid_count += 1
                if valid_cas == "N/A":
                    valid_cas = cr.normalized
            else:
                cas_stats.invalid_count += 1
                cas_stats.invalid_samples.append(
                    {
                        "raw": cr.raw,
                        "normalized": cr.normalized,
                        "reason": cr.reason,
                        "source_standard": f"DLD {collection} {spec_id}",
                        "context": row_text[:160],
                    }
                )

        raw_name = row[col_name] if col_name is not None and col_name < len(row) else ""
        if not raw_name:
            for cell in row:
                if re.search(r"[A-Za-zก-๛]{3,}", cell) and not re.match(r"^\d+$", cell.strip()):
                    raw_name = cell
                    break

        canonical, thai_name = _extract_thai_and_english_names(raw_name, row_text)
        if not canonical or len(canonical) < 2 or _BOILERPLATE_LINE_RE.search(canonical):
            continue

        formula = ""
        if col_formula is not None and col_formula < len(row):
            cand_f = normalize_molecular_formula(row[col_formula])
            if is_plausible_formula(cand_f):
                formula = cand_f
        if not formula:
            fs = _extract_formulas(row_text)
            formula = fs[0] if fs else ""

        grades = _extract_grades(row[col_grade] if col_grade is not None and col_grade < len(row) else row_text)
        has_chem_evidence = bool(
            valid_cas != "N/A"
            or formula
            or grades
            or _CHEM_SIGNAL_RE.search(row_text)
        )
        if not has_chem_evidence:
            continue

        units = _extract_units(row[col_pkg] if col_pkg is not None and col_pkg < len(row) else row_text)
        limits = _extract_gov_limits(
            " ".join(
                part
                for part in [
                    row[col_grade] if col_grade is not None and col_grade < len(row) else "",
                    row[col_purity] if col_purity is not None and col_purity < len(row) else "",
                    row[col_mw] if col_mw is not None and col_mw < len(row) else "",
                    row[col_limit] if col_limit is not None and col_limit < len(row) else "",
                    row[col_pkg] if col_pkg is not None and col_pkg < len(row) else "",
                ]
                if part
            )
            or row_text
        )

        syns: list[str] = []
        for s in [_clean_chemical_name(raw_name), formula, thai_name, *(f"{canonical}, {g}" for g in grades)]:
            if s and s != canonical and s not in syns:
                syns.append(s)

        extracted.append(
            {
                "cas_no": valid_cas,
                "canonical_name": canonical,
                "iupac_name": canonical.lower(),
                "molecular_formula": formula or "N/A",
                "thai_standard_name": thai_name,
                "synonyms": ";".join(syns),
                "allowed_units": ", ".join(units) if units else "N/A",
                "gov_standard_limit": limits,
                "source_standard": f"DLD {collection} {spec_id}",
                "collection": collection,
                "spec_id": spec_id,
            }
        )
    return extracted


def _strip_catalog_prefix(catalog_title: str) -> str:
    """Strip leading DLD catalog code prefixes like `C003-69 ` or `G025-70_` or `คว.113-69 `."""
    t = unicodedata.normalize("NFC", catalog_title or "").strip()
    t = re.sub(r"^(?:[CGT]\d{2,4}(?:-\d{1,4})*|คว\.?\s*\d{1,4}(?:-\d{1,4})*)[_\s]+", "", t)
    t = re.sub(r"\s+ครั้งที่\s*\d+\s*$", "", t)
    return t.strip(" _-")


def extract_chemical_entities_from_text(
    text: str,
    *,
    collection: str,
    stem: str,
    source_file: str = "",
    catalog_title_hint: str = "",
) -> tuple[list[dict[str, Any]], CasValidationStats]:
    """Extract structured chemical entity records and CAS mod-10 validation stats from OCR text."""
    canon_col = _canonical_collection_name(collection)
    spec_id = _extract_spec_id(stem, text)
    source_std = f"DLD {canon_col} {spec_id}"
    stats = CasValidationStats()
    entities: list[dict[str, Any]] = []

    if not text or not text.strip():
        return entities, stats

    plain_text = BeautifulSoup(text, "lxml").get_text("\n", strip=False) if "<" in text and ">" in text else text
    tables = _parse_html_tables(text) + _parse_markdown_tables(text)

    # First check multi-item tables
    multi_item_found = False
    kv_text_parts: list[str] = [plain_text]
    table_cas_seen: set[str] = set()
    for rows in tables:
        if _is_kv_spec_table(rows):
            kv_text_parts.append("\n".join(" : ".join(r) for r in rows))
        else:
            tbl_entities = _extract_entities_from_multi_item_table(
                rows,
                collection=canon_col,
                spec_id=spec_id,
                cas_stats=stats,
            )
            if tbl_entities:
                multi_item_found = True
                for ent in tbl_entities:
                    if ent.get("cas_no") and ent["cas_no"] != "N/A":
                        table_cas_seen.add(ent["cas_no"])
                    if source_file:
                        ent["source_file"] = source_file
                    entities.append(ent)

    combined_text = "\n".join(kv_text_parts)
    prose_only_text = re.sub(r"<table\b[^>]*>.*?</table>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    prose_plain = BeautifulSoup(prose_only_text, "lxml").get_text("\n", strip=False) if "<" in prose_only_text and ">" in prose_only_text else prose_only_text

    # Audit CAS numbers in prose (skipping multi-item tables already audited above)
    cas_source_text = combined_text if not multi_item_found else prose_plain
    cas_results = extract_cas_candidates(cas_source_text)
    valid_cas_list: list[str] = []
    for cr in cas_results:
        if multi_item_found and cr.normalized in table_cas_seen:
            continue
        stats.total_candidates += 1
        if cr.is_valid:
            stats.valid_count += 1
            if cr.normalized not in valid_cas_list:
                valid_cas_list.append(cr.normalized)
        else:
            stats.invalid_count += 1
            stats.invalid_samples.append(
                {
                    "raw": cr.raw,
                    "normalized": cr.normalized,
                    "reason": cr.reason,
                    "source_standard": source_std,
                    "context": spec_id,
                }
            )

    _instrument_re = re.compile(
        r"^(?:เครื่อง|ชุดเครื่องมือ|ชุดวิเคราะห์|ตู้|Spectrophotometer|Chromatograph|Mass\s*Spectromet|HPLC|UHPLC|MALDI)",
        re.IGNORECASE,
    )
    primary_cas_assigned: str | None = None
    primary_doc_canonical: str = ""
    # For single-chemical spec sheets (especially spec-c1; multi-component kits/equipment use table/CAS line extraction)
    if canon_col == "spec-c1" or (not multi_item_found and canon_col != "downloads_science" and not valid_cas_list):
        primary_raw_name = _extract_primary_doc_name(combined_text, stem)
        if (not primary_raw_name or _SPEC_CODE_RE.match(primary_raw_name)) and catalog_title_hint:
            primary_raw_name = _strip_catalog_prefix(catalog_title_hint)
        formulas = _extract_formulas(text)
        grades = _extract_grades(combined_text)
        units = _extract_units(combined_text)
        limits = _extract_gov_limits(combined_text)

        if canon_col == "spec-c1" or (primary_raw_name and (formulas or grades)):
            canonical, thai_name = _extract_thai_and_english_names(primary_raw_name or spec_id, combined_text)
            if _SPEC_CODE_RE.match(canonical) and catalog_title_hint:
                canonical, fallback_thai = _extract_thai_and_english_names(_strip_catalog_prefix(catalog_title_hint), combined_text)
                thai_name = thai_name or fallback_thai

            # Do not let a multi-analyte mixture record steal the first ingredient's CAS number
            is_mixture_doc = False
            if len(valid_cas_list) >= 2:
                first_cas = valid_cas_list[0]
                if re.search(r"ผสม|mixture|\bmix\b|multi[\-\s]|carbamates", f"{primary_raw_name} {catalog_title_hint}", re.IGNORECASE):
                    is_mixture_doc = True
                elif any(
                    first_cas in ln and re.match(r"^\s*\d+\.\d+(?:\.\d+)*\s+[A-Za-z]", ln)
                    for ln in prose_plain.splitlines()
                ):
                    is_mixture_doc = True

            primary_cas = "N/A" if is_mixture_doc else (valid_cas_list[0] if valid_cas_list else "N/A")
            primary_formula = formulas[0] if (formulas and not is_mixture_doc) else "N/A"

            if (
                canonical
                and len(canonical) >= 2
                and not _BOILERPLATE_LINE_RE.search(canonical)
                and (canon_col == "spec-c1" or not _instrument_re.search(canonical))
            ):
                primary_cas_assigned = primary_cas
                primary_doc_canonical = canonical
                syns: list[str] = []
                for s in [
                    primary_formula if primary_formula != "N/A" else "",
                    thai_name,
                    *(f"{canonical}, {g}" for g in grades),
                ]:
                    if s and s != canonical and s not in syns:
                        syns.append(s)

                iupac = canonical.lower()
                m_iupac = re.search(r"(?:IUPAC(?:\s*Name)?)\s*[:=\-]?\s*([^\n;]{3,140})", combined_text, re.IGNORECASE)
                if m_iupac:
                    iupac = m_iupac.group(1).strip()

                ent: dict[str, Any] = {
                    "cas_no": primary_cas,
                    "canonical_name": canonical,
                    "iupac_name": iupac,
                    "molecular_formula": primary_formula,
                    "thai_standard_name": thai_name,
                    "synonyms": ";".join(syns),
                    "allowed_units": ", ".join(units) if units else "N/A",
                    "gov_standard_limit": limits,
                    "source_standard": source_std,
                    "collection": canon_col,
                    "spec_id": spec_id,
                }
                if source_file:
                    ent["source_file"] = source_file
                entities.append(ent)

    # Extract additional CAS-anchored analytes/reagents mentioned in prose lines
    seen_cas_extracted = set(table_cas_seen)
    if primary_cas_assigned and primary_cas_assigned != "N/A":
        seen_cas_extracted.add(primary_cas_assigned)
    extra_cas_pool = [c for c in valid_cas_list if c not in seen_cas_extracted]
    if extra_cas_pool:
        _top_sep_re = re.compile(
            r"(?:\bCAS(?:\s*(?:No\.?|Number|RN|#))?\s*[:=\-]?|\s+(?:และ|หรือ)\s+|[1-9๑-๙][0-9๐-๙]{1,6}\s*[-–—−‐‑‒]\s*[0-9๐-๙]{2}\s*[-–—−‐‑‒]\s*[0-9๐-๙]|[,;|])",
            re.IGNORECASE,
        )

        def _split_top_level_segments(txt: str) -> list[str]:
            parts: list[str] = []
            buf: list[str] = []
            depth = 0
            idx = 0
            n_len = len(txt)
            while idx < n_len:
                ch = txt[idx]
                if ch in "([":
                    depth += 1
                    buf.append(ch)
                    idx += 1
                elif ch in ")]":
                    depth = max(0, depth - 1)
                    buf.append(ch)
                    idx += 1
                elif depth == 0:
                    m_sep = _top_sep_re.match(txt, idx)
                    if m_sep:
                        parts.append("".join(buf))
                        buf = []
                        idx = m_sep.end()
                        continue
                    buf.append(ch)
                    idx += 1
                else:
                    buf.append(ch)
                    idx += 1
            parts.append("".join(buf))
            return parts

        for line in prose_plain.splitlines():
            line_clean = line.strip()
            if not line_clean:
                continue
            for m_cas in _CAS_TEXT_RE.finditer(line_clean):
                vr = validate_cas_number(m_cas.group(0))
                if not vr.is_valid or vr.normalized in seen_cas_extracted:
                    continue
                if canon_col == "spec-c1" and re.search(r"(?:impurity|imp\.|ไม่เกิน|<=|≤|max)", line_clean, re.IGNORECASE):
                    continue
                # Extract local span immediately before this CAS (outside balanced parens, after any prior CAS)
                prefix = line_clean[: m_cas.start()]
                seg_parts = _split_top_level_segments(prefix)
                local_hint = ""
                for part in reversed(seg_parts):
                    cand = part.strip(" ([:=-.")
                    if cand and re.search(r"[A-Za-zก-๛]{2,}", cand) and not re.match(r"^(?:No|Number|RN|CAS)\b", cand, re.IGNORECASE):
                        local_hint = cand
                        break
                # Handle dual-CAS qualifier immediately following CAS, e.g. `133305-89-2 (Component B1b)`
                hint_plain = _strip_latex_prose(local_hint).strip(" ()")
                suffix_after = line_clean[m_cas.end() :].strip()
                m_post_comp = re.match(r"^\(([^()]{3,60})\)", suffix_after)
                if m_post_comp and primary_doc_canonical and (not hint_plain or re.match(r"^Component\b", hint_plain, re.IGNORECASE)):
                    local_hint = f"{primary_doc_canonical} ({_strip_latex_prose(m_post_comp.group(1)).strip()})"
                elif not local_hint:
                    local_hint = line_clean
                local_hint = _CAS_TEXT_RE.sub("", local_hint).strip(" ,;:-.")
                c_name, th_name = _extract_thai_and_english_names(local_hint, line_clean)
                if not c_name or len(c_name) < 2 or _BOILERPLATE_LINE_RE.search(c_name):
                    continue
                seen_cas_extracted.add(vr.normalized)
                line_formulas = _extract_formulas(local_hint)
                line_units = _extract_units(line_clean)
                line_limits = _extract_gov_limits(line_clean)
                extra_ent: dict[str, Any] = {
                    "cas_no": vr.normalized,
                    "canonical_name": c_name,
                    "iupac_name": c_name.lower(),
                    "molecular_formula": line_formulas[0] if line_formulas else "N/A",
                    "thai_standard_name": th_name,
                    "synonyms": ";".join(s for s in [line_formulas[0] if line_formulas else "", th_name] if s),
                    "allowed_units": ", ".join(line_units) if line_units else "N/A",
                    "gov_standard_limit": line_limits,
                    "source_standard": source_std,
                    "collection": canon_col,
                    "spec_id": spec_id,
                }
                if source_file:
                    extra_ent["source_file"] = source_file
                entities.append(extra_ent)

    return entities, stats


def _make_dld_chem_id(cas_no: str, canonical_name: str, spec_id: str, used_ids: set[str]) -> str:
    """Create a deterministic, collision-free `chem_id` that never overwrites seed IDs."""
    if cas_no and cas_no != "N/A":
        base = f"DLD-CAS-{cas_no}"
    else:
        slug = re.sub(r"[^A-Za-z0-9]+", "-", canonical_name.upper()).strip("-")[:24] or "SPEC"
        digest = hashlib.sha256(f"{spec_id}:{canonical_name}".encode("utf-8")).hexdigest()[:6].upper()
        base = f"DLD-{slug}-{digest}"
    candidate = base
    suffix = 2
    while candidate in used_ids:
        candidate = f"{base}-{suffix}"
        suffix += 1
    used_ids.add(candidate)
    return candidate


def deduplicate_entities(
    raw_entities: list[dict[str, Any]],
    seed_records: list[dict[str, str]] | None = None,
    *,
    exclude_seed_covered: bool = False,
) -> list[dict[str, str]]:
    """Merge duplicate chemical records across DLD specs while preserving all 40 seed IDs."""
    seeds = seed_records if seed_records is not None else SEED_GLOSSARY_RECORDS
    seed_ids = {r["chem_id"] for r in seeds}
    seed_cas = {r["cas_no"]: r for r in seeds if r.get("cas_no") and r["cas_no"] != "N/A"}

    grouped: dict[str, dict[str, Any]] = {}
    for ent in raw_entities:
        cas = str(ent.get("cas_no") or "N/A").strip()
        cname = str(ent.get("canonical_name") or "").strip()
        if not cname:
            continue
        if cas != "N/A":
            if not is_valid_cas(cas):
                cas = "N/A"
        key = f"cas:{cas}" if cas != "N/A" else f"name:{re.sub(r'[^a-z0-9ก-๛]+', '', cname.lower())}"
        if not key or key == "name:":
            continue

        if key not in grouped:
            grouped[key] = {
                "cas_no": cas,
                "canonical_name": cname,
                "iupac_name": str(ent.get("iupac_name") or cname.lower()).strip(),
                "molecular_formula": str(ent.get("molecular_formula") or "N/A").strip(),
                "thai_standard_name": str(ent.get("thai_standard_name") or "").strip(),
                "synonyms": [],
                "allowed_units": [],
                "gov_limits": [],
                "source_standards": [],
                "spec_ids": [],
            }

        bucket = grouped[key]
        if bucket["molecular_formula"] == "N/A" and ent.get("molecular_formula") not in (None, "", "N/A"):
            bucket["molecular_formula"] = str(ent["molecular_formula"]).strip()
        if not bucket["thai_standard_name"] and ent.get("thai_standard_name"):
            bucket["thai_standard_name"] = str(ent["thai_standard_name"]).strip()
        # Prefer cleaner English name if current one looks like spec code
        if _SPEC_CODE_RE.match(bucket["canonical_name"]) and not _SPEC_CODE_RE.match(cname):
            bucket["canonical_name"] = cname
            bucket["iupac_name"] = str(ent.get("iupac_name") or cname.lower()).strip()

        for syn in [cname, *(str(ent.get("synonyms") or "").split(";"))]:
            s_clean = syn.strip()
            if s_clean and s_clean != bucket["canonical_name"] and s_clean not in bucket["synonyms"]:
                bucket["synonyms"].append(s_clean)

        for u in str(ent.get("allowed_units") or "").split(","):
            u_clean = u.strip()
            if u_clean and u_clean != "N/A" and u_clean not in bucket["allowed_units"]:
                bucket["allowed_units"].append(u_clean)

        lim = str(ent.get("gov_standard_limit") or "").strip()
        src = str(ent.get("source_standard") or "").strip()
        spec_id = str(ent.get("spec_id") or "").strip()
        if src and src not in bucket["source_standards"]:
            bucket["source_standards"].append(src)
        if spec_id and spec_id not in bucket["spec_ids"]:
            bucket["spec_ids"].append(spec_id)
        tagged_lim = f"[{spec_id}] {lim}" if (spec_id and lim and lim != "DLD analytical specification") else lim
        if tagged_lim and tagged_lim not in bucket["gov_limits"]:
            bucket["gov_limits"].append(tagged_lim)

    used_ids = set(seed_ids)
    out: list[dict[str, str]] = []
    for key, b in grouped.items():
        cas = b["cas_no"]
        if exclude_seed_covered and cas in seed_cas:
            seed_src = seed_cas[cas].get("source_standard", "")
            new_specs = [sp for sp in b["spec_ids"] if sp and sp not in seed_src]
            if not new_specs:
                continue

        spec_tag = b["spec_ids"][0] if b["spec_ids"] else "DLD"
        chem_id = _make_dld_chem_id(cas, b["canonical_name"], spec_tag, used_ids)
        out.append(
            {
                "chem_id": chem_id,
                "cas_no": cas,
                "canonical_name": b["canonical_name"],
                "iupac_name": b["iupac_name"] or b["canonical_name"].lower(),
                "molecular_formula": b["molecular_formula"] or "N/A",
                "thai_standard_name": b["thai_standard_name"],
                "synonyms": ";".join(b["synonyms"][:20]),
                "allowed_units": ", ".join(b["allowed_units"]) if b["allowed_units"] else "N/A",
                "gov_standard_limit": " | ".join(b["gov_limits"][:6]) or "DLD analytical specification",
                "source_standard": "; ".join(b["source_standards"][:10]),
            }
        )
    return out


def _filter_html_table_chemical_rows(table_html: str) -> str:
    """Keep HTML `<table>` intact if chemically relevant, stripping pure procurement/IT/furniture rows."""
    soup = BeautifulSoup(table_html, "lxml")
    tbl = soup.find("table")
    if tbl is None:
        return ""

    all_trs = tbl.find_all("tr")
    if not all_trs:
        return ""

    # Separate thead vs tbody rows cleanly
    thead = tbl.find("thead")
    tbody = tbl.find("tbody")
    head_trs = thead.find_all("tr") if thead else []
    body_trs = tbody.find_all("tr", recursive=False) if tbody else [tr for tr in all_trs if tr not in head_trs]

    if not head_trs and body_trs:
        # Promote leading <th>-only rows into head_trs for inspection
        idx = 0
        while idx < len(body_trs) and body_trs[idx].find("th", recursive=False) and not body_trs[idx].find("td", recursive=False):
            head_trs.append(body_trs[idx])
            idx += 1
        body_trs = body_trs[idx:]

    # Track whether any rowspan is active across rows so we never orphan rowspan cells
    kept_body: list[Tag] = []
    any_chem_in_table = bool(_CHEM_SIGNAL_RE.search(tbl.get_text(" ", strip=True)))
    for tr in body_trs:
        row_txt = tr.get_text(" ", strip=True)
        has_rowspan = any(int(c.get("rowspan", 1)) > 1 for c in tr.find_all(["td", "th"]) if str(c.get("rowspan", "1")).isdigit())
        is_boiler = bool(_BOILERPLATE_LINE_RE.search(row_txt)) and not bool(_CHEM_SIGNAL_RE.search(row_txt))
        if is_boiler and not has_rowspan:
            continue
        if any_chem_in_table or _CHEM_SIGNAL_RE.search(row_txt):
            kept_body.append(tr)

    if not kept_body:
        return ""

    thead_str = f"<thead>{''.join(str(r) for r in head_trs)}</thead>" if head_trs else ""
    tbody_str = f"<tbody>{''.join(str(r) for r in kept_body)}</tbody>"
    return f"<table>{thead_str}{tbody_str}</table>"


def extract_chemical_sections_markdown(
    text: str,
    *,
    collection: str,
    stem: str,
    title_hint: str = "",
) -> ChemicalSectionResult:
    """Filter multi-section equipment/kit specs to retain analytical/chemical parts and strip boilerplate."""
    canon_col = _canonical_collection_name(collection)
    spec_id = _extract_spec_id(stem, text)

    if not text or not text.strip():
        return ChemicalSectionResult(False, 0.0, 0, 0, "", [])

    plain_full = BeautifulSoup(text, "lxml").get_text(" ", strip=True) if "<" in text and ">" in text else text
    chem_hits = _CHEM_SIGNAL_RE.findall(plain_full)
    cas_hits = [c for c in extract_cas_candidates(plain_full) if c.is_valid]
    boiler_hits = _BOILERPLATE_HEADING_RE.findall(plain_full)

    relevance_score = float(len(chem_hits) + 3 * len(cas_hits))
    if len(chem_hits) == 0 and len(cas_hits) == 0:
        return ChemicalSectionResult(False, 0.0, 0, 1, "", [])

    # Require minimal chemical density when document is predominantly policy/admin
    if relevance_score < 2.0 and len(boiler_hits) >= 3:
        return ChemicalSectionResult(False, relevance_score, 0, len(boiler_hits), "", [])

    # Pre-clean LaTeX signature arrays & non-table HTML layout wrappers (preserving <table> intact)
    cleaned_input = re.sub(r"\$?\\begin\{array\}.*?\\end\{array\}\$?", " ", text, flags=re.DOTALL)
    # Convert non-table HTML layout tags (<div>, <h3...>, <br>) into clean Markdown/text lines
    table_placeholders: list[str] = []

    def _stash_table(m: re.Match[str]) -> str:
        table_placeholders.append(m.group(0))
        return f"\n\n@@TABLE_{len(table_placeholders) - 1}@@\n\n"

    stashed = re.sub(r"<table\b[^>]*>.*?</table>", _stash_table, cleaned_input, flags=re.IGNORECASE | re.DOTALL)
    if "<" in stashed and ">" in stashed:
        stashed = re.sub(r"<br\s*/?>", "\n", stashed, flags=re.IGNORECASE)
        stashed = re.sub(r"<h([1-6])\b[^>]*>(.*?)</h\1>", lambda m: f"\n{'#' * int(m.group(1))} {BeautifulSoup(m.group(2), 'lxml').get_text(' ', strip=True)}\n", stashed, flags=re.IGNORECASE | re.DOTALL)
        stashed = re.sub(r"</?(?:div|span|p)\b[^>]*>", "\n", stashed, flags=re.IGNORECASE)
    for idx, tbl_html in enumerate(table_placeholders):
        stashed = stashed.replace(f"@@TABLE_{idx}@@", tbl_html)

    # Split preserving <table> blocks while filtering sections & lines
    table_re = re.compile(r"<table\b[^>]*>.*?</table>", re.IGNORECASE | re.DOTALL)
    segments: list[tuple[str, str]] = []
    cursor = 0
    for m in table_re.finditer(stashed):
        if m.start() > cursor:
            segments.append(("text", stashed[cursor : m.start()]))
        segments.append(("table", m.group(0)))
        cursor = m.end()
    if cursor < len(stashed):
        segments.append(("text", stashed[cursor:]))

    kept_blocks: list[str] = []
    pending_heading: str | None = None
    kept_sections = 0
    stripped_sections = 0
    in_boilerplate_section = False
    detected_topics: list[str] = []
    for tok in chem_hits:
        t_clean = tok.strip()
        if t_clean and t_clean.lower() not in {x.lower() for x in detected_topics}:
            detected_topics.append(t_clean)
            if len(detected_topics) >= 12:
                break

    doc_title = title_hint.strip()
    if not doc_title:
        for ln in plain_full.splitlines():
            st = re.sub(r"^#+\s*", "", ln.strip())
            if (
                st
                and len(st) >= 4
                and not re.match(r"^(?:หน้า|page|รายละเอียดคุณลักษณะเฉพาะ)\s*\d*$", st, re.IGNORECASE)
                and not _SPEC_CODE_RE.match(st)
                and not re.match(r"^[CGT]\d{2,4}(?:[-/]\d{2,4})?$", st, re.IGNORECASE)
            ):
                doc_title = st[:160]
                break
    if not doc_title:
        doc_title = f"DLD {canon_col} {spec_id}"

    def _is_heading_line(ln: str) -> bool:
        if re.match(r"^#{1,6}\s+", ln):
            return True
        if re.match(r"^(?:ข้อ\s*\d+|\d+\.)\s+[ก-๛A-Za-z]", ln) and len(ln) <= 120:
            if re.search(r"(?:ประกอบด้วย|มีลักษณะดังนี้|ดังนี้)\s*$", ln) or _BOILERPLATE_HEADING_RE.search(ln):
                return True
        return False

    for kind, seg in segments:
        if kind == "table":
            if in_boilerplate_section and not _CHEM_SIGNAL_RE.search(seg):
                stripped_sections += 1
                pending_heading = None
                continue
            filtered_tbl = _filter_html_table_chemical_rows(seg)
            if filtered_tbl:
                if pending_heading:
                    kept_blocks.append(pending_heading)
                    pending_heading = None
                kept_blocks.append(filtered_tbl)
                kept_sections += 1
            else:
                stripped_sections += 1
            continue

        # Process prose/heading lines
        cur_lines: list[str] = []

        def flush_cur_lines() -> None:
            nonlocal cur_lines, kept_sections, pending_heading
            non_empty = [ln for ln in cur_lines if ln.strip()]
            meaningful = [ln for ln in non_empty if not re.match(r"^<!--\s*page\s*:\s*\d+\s*-->$", ln.strip(), re.IGNORECASE)]
            if not meaningful:
                cur_lines = []
                return
            if len(meaningful) == 1 and _is_heading_line(meaningful[0]):
                pending_heading = meaningful[0]
                cur_lines = []
                return
            # Avoid duplicating the top document title line if it matches doc_title
            if len(meaningful) >= 2 and re.sub(r"^#+\s*", "", meaningful[0]).strip() == doc_title:
                cur_lines = [ln for ln in cur_lines if ln != meaningful[0]]
                non_empty = [ln for ln in cur_lines if ln.strip()]
                meaningful = [ln for ln in non_empty if not re.match(r"^<!--\s*page\s*:\s*\d+\s*-->$", ln.strip(), re.IGNORECASE)]
            txt_block = "\n".join(cur_lines).strip() if meaningful else ""
            if txt_block:
                if pending_heading and not _is_heading_line(meaningful[0]):
                    kept_blocks.append(pending_heading)
                pending_heading = None
                kept_blocks.append(txt_block)
                kept_sections += 1
            cur_lines = []

        for raw_line in seg.splitlines():
            line = raw_line.strip()
            if not line:
                if cur_lines and cur_lines[-1] != "":
                    cur_lines.append("")
                continue

            if _SIGNATURE_NAME_LINE_RE.match(line) or _PAGE_FOOTER_LINE_RE.search(line):
                stripped_sections += 1
                continue
            if re.sub(r"^#+\s*", "", line).strip() == doc_title:
                stripped_sections += 1
                continue

            is_heading = _is_heading_line(line)
            has_chem = bool(_CHEM_SIGNAL_RE.search(line))
            is_boiler_hdr = bool(_BOILERPLATE_HEADING_RE.search(line)) and not has_chem

            if is_heading:
                flush_cur_lines()
                if is_boiler_hdr or (_BOILERPLATE_LINE_RE.search(line) and not has_chem):
                    in_boilerplate_section = True
                    pending_heading = None
                    stripped_sections += 1
                    continue
                in_boilerplate_section = False
                # Skip exact duplicate of doc_title H1
                if re.sub(r"^#+\s*", "", line).strip() == doc_title:
                    continue
                cur_lines.append(line)
                continue

            if in_boilerplate_section:
                if has_chem and not _BOILERPLATE_LINE_RE.search(line):
                    cur_lines.append(line)
                else:
                    stripped_sections += 1
                continue

            if _BOILERPLATE_LINE_RE.search(line) and not has_chem:
                stripped_sections += 1
                continue

            cur_lines.append(line)

        flush_cur_lines()

    body = "\n\n".join(b for b in kept_blocks if b.strip()).strip()
    if not body:
        return ChemicalSectionResult(False, relevance_score, 0, stripped_sections + 1, "", detected_topics)

    header = (
        f"# DLD {canon_col} {spec_id}: {doc_title}\n\n"
        f"- **Source Standard:** DLD {canon_col} {spec_id}\n"
        f"- **Chemical/Analytical Topics:** {', '.join(detected_topics[:10]) if detected_topics else 'Analytical Chemistry Specification'}\n"
    )
    final_md = f"{header}\n{body}\n"
    return ChemicalSectionResult(
        is_chemical_relevant=True,
        relevance_score=relevance_score,
        kept_sections=kept_sections,
        stripped_sections=stripped_sections,
        markdown=final_md,
        detected_topics=detected_topics,
    )


def extract_custom_thai_chem_terms(
    entities: list[dict[str, Any]],
    curated_markdowns: list[str],
    existing_dict_path: Path,
) -> list[str]:
    """Extract clean, deduplicated Thai/English chemical terms absent from `custom_chem_thai_words.txt`."""
    existing = load_custom_words(existing_dict_path)
    existing_lower = {w.lower() for w in existing}

    candidates: list[str] = []
    seen_new_lower: set[str] = set()

    def maybe_add(term: str) -> None:
        t = re.sub(r"[\x00-\x1f\x7f]+", " ", unicodedata.normalize("NFC", term or ""))
        t = _strip_latex_prose(t)
        t = re.sub(r"\s+", " ", t).strip(" ,;:\"'[]{}<>|.-")
        t = _balance_parens(t)
        if not t or len(t) < 3 or len(t) > 70:
            return
        if re.match(r"^[0-9.\-/:%]+$", t) or _SPEC_CODE_RE.match(t) or _CAS_TEXT_RE.search(t):
            return
        if "$" in t or "\\" in t or "<" in t or ">" in t or "|" in t or t.count("(") != t.count(")"):
            return
        if re.search(r"[ก-๛]", t) and (
            t.startswith("สำหรับ")
            or t.endswith(("ยี่ห้อ", "ชนิด"))
            or _NON_THAI_NAME_RE.match(t)
            or re.match(r"^(?:สาร(?:ละลาย)?มาตรฐาน(?:\s+\d+)?|ตัวอย่างทดสอบความชำนาญ)$", t)
        ):
            return
        norm_t = normalize_chem_thai_text(t, preserve_thai_digits=False)
        if t.lower() in existing_lower or norm_t.lower() in existing_lower:
            return
        if t.lower() in seen_new_lower or norm_t.lower() in seen_new_lower:
            return
        # Must contain either Thai letters or >=3 ASCII letters
        if not (re.search(r"[ก-๛]{3,}", t) or re.search(r"[A-Za-z]{3,}", t)):
            return
        seen_new_lower.add(t.lower())
        seen_new_lower.add(norm_t.lower())
        candidates.append(t)

    for ent in entities:
        cname = str(ent.get("canonical_name") or "").strip()
        tname = str(ent.get("thai_standard_name") or "").strip()
        if cname and not _SPEC_CODE_RE.match(cname) and len(cname.split()) <= 5:
            maybe_add(cname)
        if tname and len(tname.split()) <= 4:
            maybe_add(tname)
        for syn in str(ent.get("synonyms") or "").split(";"):
            s = syn.strip()
            if s and len(s.split()) <= 4 and not is_plausible_formula(s):
                maybe_add(s)

    # Curated well-formed analytical/chemical Thai vocabulary observed in curated Markdown
    known_thai_domain_terms = (
        "มัลดิทอฟ", "แมสสเปกโตรมิเตอร์", "ความเป็นกรดด่าง", "ค่าการนำไฟฟ้า",
        "สารต้านจุลชีพ", "กรดอะมิโน", "การทำอนุพันธ์", "เฟสเคลื่อนที่",
        "บัฟเฟอร์มาตรฐาน", "การดูดกลืนแสง", "กรดออกซาลิก", "กรดเปอร์คลอริก",
        "กรดนิโคตินิก", "แอมโมเนียมไทโอไซยาเนต", "โซเดียมคาร์บอเนต",
        "โซเดียมอะซิเตต", "โซเดียมซัลเฟต", "โซเดียมบอโรไฮไดรด์",
        "โพแทสเซียมคาร์บอเนต", "โพแทสเซียมไอโอไดด์", "ซิงค์ซัลเฟต",
        "แคลเซียมคลอไรด์", "สารละลายบัฟเฟอร์มาตรฐาน", "คอลัมน์การ์ด",
    )
    combined_md = "\n".join(curated_markdowns)
    for md in curated_markdowns:
        for g in _extract_grades(md):
            maybe_add(g)
    for term in known_thai_domain_terms:
        if term in combined_md:
            maybe_add(term)

    return sorted(candidates, key=lambda x: (x.lower(), x))


def append_custom_terms(dict_path: Path, new_terms: list[str]) -> int:
    """Append deduplicated newly discovered terms to `custom_chem_thai_words.txt` idempotently."""
    if not new_terms:
        return 0
    existing = load_custom_words(dict_path)
    existing_lower = {w.lower() for w in existing}
    to_append = [
        t for t in new_terms
        if t.lower() not in existing_lower and normalize_chem_thai_text(t).lower() not in existing_lower
    ]
    if not to_append:
        return 0

    current_text = dict_path.read_text(encoding="utf-8") if dict_path.exists() else ""
    header_marker = "# Mined DLD Chemical Corpus Terms (Deduplicated)"
    parts = [current_text.rstrip()] if current_text.strip() else []
    if header_marker not in current_text:
        parts.append("")
        parts.append(header_marker)
    parts.extend(to_append)
    dict_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return len(to_append)


def _discover_ocr_documents(ocr_outputs_dir: Path) -> list[tuple[str, str, Path]]:
    """Group OCR outputs by `(collection_rel, stem)`, preferring `.md` over `.json`."""
    if not ocr_outputs_dir.exists():
        return []
    grouped: dict[tuple[str, str], dict[str, Path]] = {}
    for path in sorted(ocr_outputs_dir.rglob("*")):
        if not path.is_file():
            continue
        suf = path.suffix.lower()
        if suf not in (".md", ".json", ".html", ".htm"):
            continue
        rel_parent = path.parent.relative_to(ocr_outputs_dir).as_posix()
        key = (rel_parent if rel_parent != "." else "unknown", path.stem)
        grouped.setdefault(key, {})[suf] = path

    selected: list[tuple[str, str, Path]] = []
    for (col, stem), ext_map in sorted(grouped.items()):
        chosen = ext_map.get(".md") or ext_map.get(".html") or ext_map.get(".htm") or ext_map.get(".json")
        if chosen is not None:
            selected.append((col, stem, chosen))
    return selected


def mine_ocr_corpus(
    *,
    ocr_outputs_dir: Path,
    extracted_jsonl_path: Path,
    chemical_sections_dir: Path,
    sqlite_path: Path,
    duckdb_path: Path,
    custom_dict_path: Path,
    manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Mine OCR corpus, validate CAS mod-10, emit curated MD, and update SQLite/DuckDB/dict."""
    docs = _discover_ocr_documents(ocr_outputs_dir)
    manifest_meta: dict[tuple[str, str], dict[str, Any]] = {}
    manifest_by_stem: dict[str, dict[str, Any]] = {}
    if manifest_path and manifest_path.exists():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                st = str(rec.get("stem") or "").strip()
                col = _canonical_collection_name(str(rec.get("collection") or ""))
                if st:
                    manifest_meta[(col, st)] = rec
                    manifest_by_stem.setdefault(st, rec)
            except json.JSONDecodeError:
                continue

    raw_entities: list[dict[str, Any]] = []
    total_cas_stats = CasValidationStats()
    curated_markdowns: list[str] = []
    curated_files_written: list[str] = []
    skipped_non_chemical: list[str] = []
    collection_counts: dict[str, int] = {}

    for rel_col, stem, file_path in docs:
        canon_col = _canonical_collection_name(rel_col)
        collection_counts[canon_col] = collection_counts.get(canon_col, 0) + 1

        parsed = parse_ocr_output(file_path)
        text = parsed.raw_markdown_html

        m_rec = manifest_meta.get((canon_col, stem)) or manifest_by_stem.get(stem) or {}
        tier = str(m_rec.get("chem_tier") or "")
        catalog_title = str(m_rec.get("catalog_title") or "")
        if tier == "non_chemical":
            skipped_non_chemical.append(f"{rel_col}/{stem}")
            continue

        doc_entities, doc_cas_stats = extract_chemical_entities_from_text(
            text,
            collection=canon_col,
            stem=stem,
            source_file=str(file_path),
            catalog_title_hint=catalog_title,
        )
        raw_entities.extend(doc_entities)
        total_cas_stats.merge(doc_cas_stats)

        if canon_col != "spec-c1":
            title_hint = parsed.title if parsed.title != stem else _strip_catalog_prefix(catalog_title)
            sec_res = extract_chemical_sections_markdown(
                text,
                collection=canon_col,
                stem=stem,
                title_hint=title_hint,
            )
            if sec_res.is_chemical_relevant and sec_res.markdown.strip():
                out_md = chemical_sections_dir / canon_col / f"{stem}.md"
                out_md.parent.mkdir(parents=True, exist_ok=True)
                out_md.write_text(sec_res.markdown, encoding="utf-8")
                curated_markdowns.append(sec_res.markdown)
                curated_files_written.append(str(out_md))
            else:
                skipped_non_chemical.append(f"{rel_col}/{stem}")

    deduped = deduplicate_entities(raw_entities, seed_records=SEED_GLOSSARY_RECORDS)

    extracted_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with extracted_jsonl_path.open("w", encoding="utf-8") as fh:
        for rec in deduped:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    import sqlite3

    store = ChemicalEntityStore(sqlite_path=sqlite_path, duckdb_path=duckdb_path)
    seed_count = store.seed_default_analytical_chemistry_glossary()

    # Prune any stale previously-mined DLD-% rows whose IDs changed across runs (never touch seed rows)
    active_ids = {rec["chem_id"] for rec in deduped}
    with sqlite3.connect(sqlite_path) as conn:
        existing_dld_ids = {
            row[0] for row in conn.execute("SELECT chem_id FROM chemical_glossary WHERE chem_id LIKE 'DLD-%'")
        }
        stale_ids = sorted(existing_dld_ids - active_ids)
        if stale_ids:
            conn.executemany("DELETE FROM chemical_glossary WHERE chem_id = ?", [(cid,) for cid in stale_ids])
            conn.commit()
    if stale_ids and duckdb_path.exists():
        # Rebuild DuckDB cleanly on next upsert sync if stale rows were removed
        duckdb_path.unlink(missing_ok=True)

    upserted_new = store.upsert_entities(deduped)
    duck_stats = store.query_duckdb_stats()

    new_terms = extract_custom_thai_chem_terms(deduped, curated_markdowns, custom_dict_path)
    terms_added = append_custom_terms(custom_dict_path, new_terms)

    return {
        "ocr_documents_scanned": len(docs),
        "collections_scanned": collection_counts,
        "raw_entities_extracted": len(raw_entities),
        "deduped_dld_entities": len(deduped),
        "seed_records_preserved": seed_count,
        "upserted_new_records": upserted_new,
        "sqlite_total_entities": store.count_entities(),
        "duckdb_stats": duck_stats,
        "cas_validation": {
            "total_candidates": total_cas_stats.total_candidates,
            "valid_count": total_cas_stats.valid_count,
            "invalid_count": total_cas_stats.invalid_count,
            "invalid_samples": total_cas_stats.invalid_samples[:20],
        },
        "curated_markdown_count": len(curated_files_written),
        "skipped_non_chemical_count": len(skipped_non_chemical),
        "custom_terms_added": terms_added,
        "sample_extracted_records": deduped[:5],
    }
