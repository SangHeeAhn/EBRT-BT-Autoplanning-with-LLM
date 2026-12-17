# How to add data

One case is one folder. The folder name becomes the case ID.

```
data/
  P001/
    case.json            (optional) see below
    ebrt/                EBRT planning CT + RTSTRUCT + RTPLAN + RTDOSE   (subfolders allowed)
    bt/
      fx1/               BT fraction 1: CT + RTSTRUCT + RTPLAN       (*.dcm, directly under the folder)
      fx2/
      ...
```

## Required files

| Folder | File | Required | Purpose |
|---|---|---|---|
| `bt/fxN/` | RTPLAN (brachy, including dwell positions) | Required | TG-43 dose calculation, initial dwell times |
| `bt/fxN/` | RTSTRUCT | Required | DVH of HR-CTV, bladder, rectum, etc. |
| `bt/fxN/` | CT | Needed for DIR | Registration with the EBRT CT |
| `ebrt/` | RTDOSE (3D dose grid, PLAN sum) | Needed for voxel accumulation and patient-specific DVH | EBRT dose |
| `ebrt/` | RTPLAN | Recommended | Reading the number of fractions (if absent, the case.json value is used) |
| `ebrt/` | RTSTRUCT | Recommended | Patient-specific EBRT DVH summation, contour-based registration |
| `ebrt/` | CT | Needed for DIR | Registration with the BT CT |

It works even if there is no `ebrt/` folder at all. In that case only the uniform prescription assumption (EMBRACE standard) is used.

- A BT RTDOSE is not needed. The dose is computed directly from the RTPLAN with TG-43.
- The fraction to be planned this time is specified with `--fraction N`. Folders with numbers lower than N are
  regarded as "already delivered fractions", and the dwell times of their RTPLANs are treated as the values actually delivered.
- If there are several EBRT plans, as with a sequential boost, just put in all the RTPLANs and RTDOSEs.
  The per-phase EQD2 is computed with the number of fractions of the RTPLAN referenced by each RTDOSE and summed.

## Structure names

Names are mapped automatically to the standard names below (case, spaces and underscores are ignored).

| Standard name | Examples recognized |
|---|---|
| `HR_CTV` | HR-CTV, CTV_HR, HRCTV, CTV-T HR |
| `IR_CTV` | IR-CTV, CTV_IR |
| `GTV` | GTV, GTVres, GTV-T |
| `Bladder` / `Rectum` / `Sigmoid` / `Bowel` | Bladder, Rectum, Sigmoid colon, Bowel bag, Small bowel … |

If your institution uses other names, add them to `roi_aliases` in `config/default.json`
(keys are alphanumeric characters only, in lower case: `"ctvhr1": "HR_CTV"`). The guard rejects with
"검증 불가" (cannot be verified) if `HR_CTV`, `Bladder` or `Rectum` is missing.

Point A and the ICRU recto-vaginal point are read by matching the names in `point_aliases`
if they are included in the RTPLAN/RTDOSE as dose points. If absent, they are marked `not_evaluated`.

## case.json (optional)

```json
{
  "bt_planned_fractions": 5,
  "ebrt": {"dose_gy": 45.0, "fractions": 25},
  "clinical_context": "FIGO IIB, initial tumor 5 cm ... (free text passed to the text LLM·VLM)"
}
```

- `ebrt` is **the pelvic prescription used for the uniform assumption**. Do not enter the higher prescription
  of an SIB or lymph node boost. That part is reflected voxel by voxel from the RTDOSE.
- If omitted, the defaults in `config/default.json` (45 Gy/25 fx, BT 5 fx) are used.

## Anonymization

Remove identifying information (name, registration number, date of birth, institution name, dates) before putting data in this folder.
Do not write registration numbers in `clinical_context` or in folder names either. `data/` and `output/` are
excluded from the repository by `.gitignore`.

## Synthetic case

To test without patient data:

```
python tools/make_synthetic_case.py --out data/SYN001 --boost
```
