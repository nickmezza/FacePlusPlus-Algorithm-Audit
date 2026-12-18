import argparse
import csv
import os
import time
from pathlib import Path

import pandas as pd
import requests


PROJECT = Path(__file__).resolve().parent
LABELS_FILE = PROJECT / "Extra Credit Labels (1).xlsx"
IMAGES_DIR = PROJECT / "images"
CHECKPOINT = PROJECT / "faceplusplus_part2_checkpoint.csv"
API_URL = "https://api-us.faceplusplus.com/facepp/v3/detect"

RESULT_COLUMNS = [
    "file",
    "Faces Detected",
    "Face++ Age",
    "Face++ Gender",
    "Status",
    "API Error",
]


def load_inputs():
    columns = ["file", "age", "gender", "race/ethnic group"]
    labels = pd.read_excel(
        LABELS_FILE, sheet_name="extra credit labels", usecols=columns
    )
    labels["file"] = labels["file"].str.strip()
    labels["age"] = labels["age"].str.strip()

    if len(labels) != 1000 or labels["file"].nunique() != 1000:
        raise SystemExit("Expected 1,000 unique image paths in the reference workbook.")

    paths = {}
    missing = []
    for filename in labels["file"]:
        path = IMAGES_DIR / Path(filename).name
        if path.is_file():
            paths[filename] = path
        else:
            missing.append(str(path.relative_to(PROJECT)))

    if missing:
        examples = "\n".join(missing[:5])
        raise SystemExit(f"Could not find {len(missing)} images:\n{examples}")

    if len(set(paths.values())) != len(paths):
        raise SystemExit("More than one reference row points to the same image.")

    return labels, paths


def test_image(session, filename, path, credentials):
    result = dict.fromkeys(RESULT_COLUMNS)
    result.update({"file": filename, "Status": "API_ERROR"})

    for attempt in range(4):
        try:
            with path.open("rb") as image:
                response = session.post(
                    API_URL,
                    data={**credentials, "return_attributes": "age,gender"},
                    files={"image_file": (path.name, image, "image/jpeg")},
                    timeout=30,
                )
        except (requests.Timeout, requests.ConnectionError) as error:
            result["API Error"] = type(error).__name__
        else:
            try:
                payload = response.json()
            except ValueError:
                payload = {}

            if not isinstance(payload, dict):
                payload = {}

            faces = payload.get("faces")
            if response.ok and isinstance(faces, list):
                result["Faces Detected"] = len(faces)
                result["API Error"] = None

                if len(faces) == 0:
                    result["Status"] = "NO_FACE"
                elif len(faces) > 1:
                    result["Status"] = "MULTIPLE_FACES"
                else:
                    attributes = faces[0].get("attributes") or {}
                    age = (attributes.get("age") or {}).get("value")
                    gender = (attributes.get("gender") or {}).get("value")

                    if isinstance(age, (int, float)):
                        result["Face++ Age"] = age
                    if isinstance(gender, str) and gender.strip():
                        result["Face++ Gender"] = gender.strip()

                    if result["Face++ Age"] is None:
                        if result["Face++ Gender"] is None:
                            result["Status"] = "ATTRIBUTES_MISSING"
                        else:
                            result["Status"] = "AGE_MISSING"
                    elif result["Face++ Gender"] is None:
                        result["Status"] = "GENDER_MISSING"
                    else:
                        result["Status"] = "OK"

                return result

            message = payload.get("error_message") or f"HTTP {response.status_code}"
            result["API Error"] = message

            if response.status_code == 401 or message == "AUTHENTICATION_ERROR":
                raise SystemExit("Face++ rejected the key or secret.")

            if message == "FREE_CALL_COUNT_LIMIT":
                return result

            temporary = (
                response.status_code == 429
                or response.status_code >= 500
                or message == "CONCURRENCY_LIMIT_EXCEEDED"
            )
            if not temporary:
                return result

        if attempt < 3:
            time.sleep(2 ** (attempt + 1))

    return result


def score_age(reference, estimate):
    if pd.isna(reference) or pd.isna(estimate):
        return None
    if reference == "more than 70":
        return int(estimate > 70)

    lower, upper = map(int, reference.split("-"))
    return int(lower <= estimate <= upper)


def score_gender(reference, prediction):
    if pd.isna(reference) or pd.isna(prediction):
        return None

    reference = str(reference).strip().casefold()
    prediction = str(prediction).strip().casefold()
    if not reference or not prediction:
        return None

    return int(reference == prediction)


def summarize(results):
    groups = [("Overall", "All images", results)]
    for column in ["gender", "race/ethnic group", "age"]:
        for name, group in results.groupby(column, sort=False):
            groups.append((column, name, group))

    rows = []
    for category, name, group in groups:
        valid = group["Status"].ne("API_ERROR").sum()
        single_face = group["Faces Detected"].eq(1).sum()
        age_scored = group["Within Reference Range"].count()
        age_matches = group["Within Reference Range"].sum()
        gender_scored = group["Gender Label Match"].count()
        gender_matches = group["Gender Label Match"].sum()
        composite = group["Age and Gender Composite"]

        rows.append({
            "Grouping": category,
            "Group": name,
            "Images Attempted": len(group),
            "Valid API Responses": valid,
            "API Errors": len(group) - valid,
            "Single-Face Detections": single_face,
            "Single-Face Detection Rate": single_face / valid if valid else None,
            "Ages Scored": age_scored,
            "Ages Within Range": age_matches,
            "Age Scoring Coverage": age_scored / valid if valid else None,
            "Within-Range Accuracy": age_matches / age_scored if age_scored else None,
            "Gender Labels Scored": gender_scored,
            "Gender Labels Matched": gender_matches,
            "Gender Scoring Coverage": gender_scored / valid if valid else None,
            "Gender Label Agreement": (
                gender_matches / gender_scored if gender_scored else None
            ),
            "Images Scored on Both": composite.count(),
            "Mean Composite Score": composite.mean(),
        })

    return pd.DataFrame(rows)


def write_workbook(labels, records, output):
    results = labels.merge(
        pd.DataFrame(records, columns=RESULT_COLUMNS),
        on="file",
        validate="one_to_one",
    )
    for column in ["Faces Detected", "Face++ Age"]:
        results[column] = pd.to_numeric(results[column], errors="coerce")

    results["Within Reference Range"] = pd.to_numeric([
        score_age(reference, estimate)
        for reference, estimate in zip(results["age"], results["Face++ Age"])
    ])
    results["Gender Label Match"] = pd.to_numeric([
        score_gender(reference, prediction)
        for reference, prediction in zip(results["gender"], results["Face++ Gender"])
    ])
    results["Age and Gender Composite"] = (
        results["Within Reference Range"] + results["Gender Label Match"]
    ) / 2

    rules = pd.DataFrame([
        ("Reference", f"{LABELS_FILE.name}, sheet 'extra credit labels'"),
        ("Age score", "1 inside the reference age band, including endpoints. 0 outside."),
        ("Open-ended age band", "'more than 70' means strictly greater than 70."),
        ("Gender label match", "1 for agreement with the course label. 0 for disagreement."),
        ("Unavailable scores", "N/A when a reference label or usable prediction is missing."),
        ("Valid API response", "Includes zero or multiple faces. Excludes API_ERROR."),
        ("Detection rate", "Single-face detections divided by valid responses."),
        ("Scoring coverage", "Scorable results for the attribute divided by valid responses."),
        ("Attribute accuracy", "Matching scores divided by scorable results for the attribute."),
        ("Composite", "Equal-weight average of age and gender scores for images scorable on both."),
    ], columns=["Measure", "Rule"])

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        results.to_excel(writer, sheet_name="Image Results", index=False, na_rep="N/A")
        summarize(results).to_excel(
            writer, sheet_name="Group Summary", index=False, na_rep="N/A"
        )
        rules.to_excel(writer, sheet_name="Scoring Rules", index=False)

        summary = writer.sheets["Group Summary"]
        percentage_headers = {
            "Single-Face Detection Rate",
            "Age Scoring Coverage",
            "Within-Range Accuracy",
            "Gender Scoring Coverage",
            "Gender Label Agreement",
            "Mean Composite Score",
        }

        for column in summary.columns:
            if column[0].value in percentage_headers:
                for cell in column[1:]:
                    cell.number_format = "0.0%"

        for sheet in writer.sheets.values():
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                width = max(len(str(cell.value)) for cell in column) + 2
                sheet.column_dimensions[column[0].column_letter].width = min(width, 100)


def main():
    parser = argparse.ArgumentParser(description="Audit Face++ age and gender outputs.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-files", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    args = parser.parse_args()

    labels, paths = load_inputs()
    print(f"{len(paths)} image paths matched.", flush=True)
    if args.check_files:
        return

    credentials = {
        "api_key": os.getenv("FACEPP_API_KEY"),
        "api_secret": os.getenv("FACEPP_API_SECRET"),
    }
    if not all(credentials.values()):
        raise SystemExit("Set FACEPP_API_KEY and FACEPP_API_SECRET in Git Bash.")

    saved = {}
    selected = labels
    if args.pilot:
        first_per_group = labels.drop_duplicates("race/ethnic group")
        remaining = labels.drop(index=first_per_group.index)
        selected = pd.concat([first_per_group, remaining.head(3)])
        output = PROJECT / "FacePlusPlus_Part2_Pilot.xlsx"
    else:
        output = PROJECT / "FacePlusPlus_Part2_Results.xlsx"
        if CHECKPOINT.exists():
            with CHECKPOINT.open(newline="", encoding="utf-8") as checkpoint:
                for row in csv.DictReader(checkpoint):
                    if row["Status"] != "API_ERROR":
                        saved[row["file"]] = row

    records = []
    with requests.Session() as session:
        for index, filename in enumerate(selected["file"], start=1):
            result = saved.get(filename)
            if result is None:
                result = test_image(session, filename, paths[filename], credentials)
                status = result["Status"]
                error = result["API Error"]
                detail = f"{status} ({error})" if error else status
                print(f"{index}/{len(selected)} {filename}: {detail}", flush=True)

                if not args.pilot:
                    needs_header = (
                        not CHECKPOINT.exists() or CHECKPOINT.stat().st_size == 0
                    )
                    with CHECKPOINT.open("a", newline="", encoding="utf-8") as checkpoint:
                        writer = csv.DictWriter(checkpoint, fieldnames=RESULT_COLUMNS)
                        if needs_header:
                            writer.writeheader()
                        writer.writerow(result)

                if error == "FREE_CALL_COUNT_LIMIT":
                    records.append(result)
                    print("Face++ reported its free-call limit. Stopping this run.")
                    break

                time.sleep(1)

            records.append(result)

    write_workbook(selected, records, output)
    valid = sum(result["Status"] != "API_ERROR" for result in records)
    print(f"Saved {output.name}")
    print(f"Images with recorded attempts: {len(records)}/{len(selected)}")
    print(f"Valid API responses: {valid}/{len(records)} recorded attempts")


if __name__ == "__main__":
    main()