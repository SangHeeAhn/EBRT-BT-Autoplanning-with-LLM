"""Automatic DICOM classification — sorts mixed files into the case folder structure.

File and folder names are ignored; only DICOM tags are used.

  1) Split by patient (PatientID).
  2) Group files with the same Frame of Reference (= same imaging session).
  3) A group containing a brachy RTPLAN is a BT fraction; one containing an external-beam RTPLAN or its RTDOSE
     is treated as EBRT. An RTDOSE follows the RTPLAN it references.
  4) BT fractions are numbered fx1, fx2, ... in order of plan date and time. When a new group arrives for an
     already organized case, it is added under the next number.

The case folder name is a hash of the PatientID (so that no registration number is left in paths or logs).
The ID to show on screen is kept in patient_label of case.json.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import pydicom

TAGS = ["Modality", "PatientID", "PatientName", "FrameOfReferenceUID", "SOPInstanceUID",
        "SeriesInstanceUID", "StudyDate", "RTPlanDate", "RTPlanTime", "RTPlanLabel",
        "InstanceCreationDate", "InstanceCreationTime", "StructureSetDate", "StructureSetTime",
        "BeamSequence", "IonBeamSequence", "SourceSequence", "BrachyTreatmentType",
        "ReferencedRTPlanSequence", "ReferencedFrameOfReferenceSequence",
        "ReferencedStructureSetSequence", "DoseSummationType", "NumberOfFrames",
        "FractionGroupSequence", "SeriesDescription"]
IMAGE = ("CT", "MR")
# Extensions that are clearly not DICOM. Every other file is read and tried — files exported by a TPS are named
# by UID, like "CT.1.2.840.....123", so they cannot be told apart by extension.
NOT_DICOM = {".json", ".txt", ".png", ".jpg", ".jpeg", ".bmp", ".npz", ".npy", ".py", ".pyc",
             ".md", ".csv", ".xml", ".pdf", ".zip", ".7z", ".log", ".ini", ".db", ".html",
             ".htm", ".css", ".js", ".tmp", ".xlsx", ".xls", ".docx", ".doc", ".pptx", ".exe",
             ".bat", ".sh", ".lnk"}


def maybe_dicom(p: Path) -> bool:
    return (p.is_file() and p.suffix.lower() not in NOT_DICOM
            and p.name.upper() != "DICOMDIR" and not p.name.startswith("."))


def case_id_of(patient_id: str) -> str:
    return "P" + hashlib.sha256(str(patient_id).strip().encode("utf-8")).hexdigest()[:10]


@dataclass
class Item:
    path: Path
    modality: str
    patient_id: str
    sop_uid: str
    for_uid: str = ""
    kind: str = ""              # RTPLAN: "brachy" | "ebrt" ;  RTDOSE: kind of the referenced plan (filled in later)
    ref_plan_uid: str = ""
    ref_struct_uid: str = ""
    when: str = ""              # date-time string for sorting
    label: str = ""
    has_grid: bool = False


def read_item(path: Path) -> Item | None:
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, specific_tags=TAGS)
    except Exception:
        return None
    mod = str(getattr(ds, "Modality", ""))
    if mod not in IMAGE + ("RTSTRUCT", "RTPLAN", "RTDOSE"):
        return None
    it = Item(path=path, modality=mod, patient_id=str(getattr(ds, "PatientID", "") or "UNKNOWN"),
              sop_uid=str(getattr(ds, "SOPInstanceUID", "") or path.name),
              for_uid=str(getattr(ds, "FrameOfReferenceUID", "") or ""))
    date = (getattr(ds, "RTPlanDate", "") or getattr(ds, "StructureSetDate", "")
            or getattr(ds, "InstanceCreationDate", "") or getattr(ds, "StudyDate", "") or "")
    tm = (getattr(ds, "RTPlanTime", "") or getattr(ds, "StructureSetTime", "")
          or getattr(ds, "InstanceCreationTime", "") or "")
    it.when = f"{date}{str(tm).split('.')[0]:0<6}"
    if mod == "RTSTRUCT":
        seq = ds.get("ReferencedFrameOfReferenceSequence", [])
        if len(seq):
            it.for_uid = str(getattr(seq[0], "FrameOfReferenceUID", "") or "")
    elif mod == "RTPLAN":
        brachy = "SourceSequence" in ds or "BrachyTreatmentType" in ds
        it.kind = "brachy" if brachy else "ebrt"
        it.label = str(getattr(ds, "RTPlanLabel", "") or "")
        seq = ds.get("ReferencedStructureSetSequence", [])
        if len(seq):
            it.ref_struct_uid = str(getattr(seq[0], "ReferencedSOPInstanceUID", "") or "")
    elif mod == "RTDOSE":
        seq = ds.get("ReferencedRTPlanSequence", [])
        if len(seq):
            it.ref_plan_uid = str(getattr(seq[0], "ReferencedSOPInstanceUID", "") or "")
        it.has_grid = int(getattr(ds, "NumberOfFrames", 0) or 0) > 0
    return it


@dataclass
class CaseReport:
    case_id: str
    patient_label: str
    added: int = 0
    skipped: int = 0
    ebrt_files: int = 0
    fractions: dict[int, int] = field(default_factory=dict)       # fx -> number of files added this time
    new_fractions: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"case_id": self.case_id, "patient_label": self.patient_label,
                "added": self.added, "skipped": self.skipped, "ebrt_files": self.ebrt_files,
                "fractions": {str(k): v for k, v in self.fractions.items()},
                "new_fractions": self.new_fractions, "warnings": self.warnings}


def _copy(it: Item, folder: Path, rep: CaseReport, move: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / f"{it.modality}_{it.sop_uid}.dcm"
    if dst.exists():
        rep.skipped += 1
        return
    (shutil.move if move else shutil.copy2)(str(it.path), str(dst))
    rep.added += 1


def _keep_latest(folder: Path, modality: str, items: list[Item]) -> None:
    """If a fraction has several RTPLAN/RTSTRUCT files, keep only the latest and move the rest to superseded/."""
    files = sorted(folder.glob(f"{modality}_*.dcm"))
    if len(files) <= 1:
        return
    when = {f"{modality}_{i.sop_uid}.dcm": i.when for i in items}

    def key(p: Path) -> str:
        if p.name in when:
            return when[p.name]
        it = read_item(p)
        return it.when if it else ""
    files.sort(key=key)
    old = folder / "superseded"
    old.mkdir(exist_ok=True)
    for p in files[:-1]:
        shutil.move(str(p), str(old / p.name))


def ingest(source: str | Path, data_root: str | Path, move: bool = False,
           merge_patients: bool = False) -> list[CaseReport]:
    """Sort every DICOM under source into data_root/<case>/... .

    merge_patients: when EBRT and BT were exported with different PatientIDs, treat all files as
    one patient (the most frequent PatientID is used).
    """
    source, data_root = Path(source), Path(data_root)
    dr = data_root.resolve()
    # Skip its contents (already organized cases) only when source contains data_root.
    # If source itself is an original folder inside data_root, the user specified it, so read it as is.
    inside = dr == source.resolve() or dr in source.resolve().parents
    items = [it for p in sorted(source.rglob("*"))
             if maybe_dicom(p)
             and (inside or (dr != p.resolve().parent and dr not in p.resolve().parents))
             and (it := read_item(p)) is not None]
    if merge_patients and items:
        # Prefer the PatientID of the brachy RTPLAN. At institutions that export EBRT anonymized, every patient's
        # EBRT carries the same ID, so picking the side with more files would merge different patients into one case.
        ids = [it.patient_id for it in items if it.modality == "RTPLAN" and it.kind == "brachy"]
        if len(set(ids)) > 1:
            raise ValueError("brachy RTPLAN의 PatientID가 2가지 이상입니다 — 환자별 폴더를 따로 지정하십시오.")
        if not ids:
            ids = [it.patient_id for it in items]
        main = max(sorted(set(ids)), key=ids.count)
        for it in items:
            it.patient_id = main
    by_patient: dict[str, list[Item]] = {}
    for it in items:
        by_patient.setdefault(it.patient_id, []).append(it)

    reports = []
    for pid, its in by_patient.items():
        cid = case_id_of(pid)
        root = data_root / cid
        rep = CaseReport(case_id=cid, patient_label=pid)
        meta_path = root / "case.json"
        meta = json.loads(meta_path.read_text("utf-8")) if meta_path.is_file() else {}
        ing = meta.setdefault("ingest", {"fractions": [], "ebrt_for": []})
        meta.setdefault("patient_label", pid)

        plans = {i.sop_uid: i for i in its if i.modality == "RTPLAN"}
        structs = {i.sop_uid: i for i in its if i.modality == "RTSTRUCT"}
        for p in plans.values():                      # a plan without a FoR follows its referenced RTSTRUCT
            if not p.for_uid and p.ref_struct_uid in structs:
                p.for_uid = structs[p.ref_struct_uid].for_uid
        for d in (i for i in its if i.modality == "RTDOSE"):
            ref = plans.get(d.ref_plan_uid)
            if ref is not None:
                d.kind, d.for_uid = ref.kind, ref.for_uid or d.for_uid

        groups: dict[str, list[Item]] = {}
        for it in its:
            groups.setdefault(it.for_uid or "_none", []).append(it)

        known = {f["for_uid"]: int(f["fx"]) for f in ing["fractions"]}
        new_bt = []
        for for_uid, g in groups.items():
            bplans = [i for i in g if i.modality == "RTPLAN" and i.kind == "brachy"]
            is_ebrt = any((i.modality == "RTPLAN" and i.kind == "ebrt")
                          or (i.modality == "RTDOSE" and i.kind == "ebrt") for i in g)
            if bplans or for_uid in known:
                if for_uid in known:
                    fx = known[for_uid]
                    _place_fraction(g, root / "bt" / f"fx{fx}", rep, fx, move)
                else:
                    new_bt.append((max(p.when for p in bplans), for_uid, g))
            elif is_ebrt or for_uid in ing["ebrt_for"]:
                for it in g:
                    _copy(it, root / "ebrt", rep, move)
                    rep.ebrt_files += 1
                if for_uid not in ing["ebrt_for"]:
                    ing["ebrt_for"].append(for_uid)
            else:
                # image/structure group without a plan: treat it as EBRT if it has an RTDOSE (3D grid)
                if any(i.modality == "RTDOSE" and i.has_grid for i in g):
                    for it in g:
                        _copy(it, root / "ebrt", rep, move)
                        rep.ebrt_files += 1
                    ing["ebrt_for"].append(for_uid)
                    rep.warnings.append("RTPLAN 없는 RTDOSE 묶음을 EBRT로 분류했습니다 — "
                                        "분할수는 case.json의 ebrt.fractions를 씁니다.")
                else:
                    for it in g:
                        _copy(it, root / "unassigned" / (for_uid[-12:] or "none"), rep, move)
                    mods = sorted({i.modality for i in g})
                    rep.warnings.append(f"계획과 연결되지 않은 묶음({', '.join(mods)} {len(g)}개)은 "
                                        f"unassigned/에 두었습니다.")

        last_when = max((f.get("when", "") for f in ing["fractions"]), default="")
        next_fx = max(known.values(), default=0) + 1
        for when, for_uid, g in sorted(new_bt, key=lambda x: (x[0], x[1])):
            if last_when and when < last_when:
                rep.warnings.append(f"fx{next_fx}의 계획 날짜가 기존 fraction보다 앞섭니다 — "
                                    f"들어온 순서대로 번호를 붙였으니 확인하십시오.")
            _place_fraction(g, root / "bt" / f"fx{next_fx}", rep, next_fx, move)
            ing["fractions"].append({"fx": next_fx, "for_uid": for_uid, "when": when})
            rep.new_fractions.append(next_fx)
            last_when = max(last_when, when)
            next_fx += 1

        if len(ing["ebrt_for"]) > 1:
            rep.warnings.append("EBRT 묶음의 좌표계가 2개 이상입니다 (재계획 가능성) — ebrt 폴더를 확인하십시오.")
        if rep.added or not meta_path.is_file():
            root.mkdir(parents=True, exist_ok=True)
            meta_path.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
        reports.append(rep)
    return reports


def _place_fraction(g: list[Item], folder: Path, rep: CaseReport, fx: int, move: bool) -> None:
    before = rep.added
    for it in g:
        _copy(it, folder, rep, move)
    rep.fractions[fx] = rep.fractions.get(fx, 0) + rep.added - before
    for mod in ("RTPLAN", "RTSTRUCT"):
        _keep_latest(folder, mod, [i for i in g if i.modality == mod])
