#!/usr/bin/env python3
"""Pilot-only preflight for an operator-controlled, multi-pack knowledge lock.

This does not resolve dependencies, sign the lock, or guarantee that another
process cannot replace a verified file afterwards. Consumers must use the
verified bytes or an immutable store, not reopen arbitrary mutable paths.
"""
import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path


def digest_file(path):
    sha = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key: {key}")
        result[key] = value
    return result


def verify_lock(lock_path, binary):
    data = json.loads(lock_path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
    if set(data) != {"schema", "packs"} or data["schema"] != "annpack-pilot-lock-v1":
        raise ValueError("unsupported lock schema")
    packs = data["packs"]
    if not isinstance(packs, list) or not packs:
        raise ValueError("at least one pack is required")
    fields = {"name", "path", "sha256", "root", "trust_root", "channel_state",
              "retained_state", "publisher", "corpus", "channel"}
    seen, verified = set(), []
    for item in packs:
        if not isinstance(item, dict) or set(item) != fields:
            raise ValueError("invalid lock entry")
        if any(not isinstance(value, str) or not value for value in item.values()):
            raise ValueError("every field must be a non-empty string")
        if item["name"] in seen:
            raise ValueError("duplicate pack name")
        seen.add(item["name"])
        for key in ("sha256", "root"):
            if not re.fullmatch("[0-9a-f]{64}", item[key]):
                raise ValueError(f"invalid {key}")
        path = (lock_path.parent / item["path"]).resolve()
        if digest_file(path) != item["sha256"]:
            raise ValueError(f"{item['name']}: exact file digest mismatch")
        command = [binary, "verify", str(path), "--json", "--system-clock",
                   "--policy", "authorized-current",
                   "--expect-publisher", item["publisher"],
                   "--expect-corpus", item["corpus"],
                   "--expect-channel", item["channel"]]
        # The native CLI treats a missing retained-state file as first
        # contact. That is not acceptable for this preflight.
        state_path = (lock_path.parent / item["retained_state"]).resolve()
        prior = json.loads(state_path.read_text(encoding="utf-8"), object_pairs_hook=unique_object)
        if (any(prior.get(key) != item[key] for key in ("publisher", "corpus", "channel"))
                or type(prior.get("highest_sequence")) is not int
                or prior["highest_sequence"] < 0
                or not re.fullmatch("[0-9a-f]{64}", str(prior.get("statement_digest", "")))):
            raise ValueError(f"{item['name']}: invalid retained state or scope")
        state_digest = digest_file(state_path)
        for field, flag in (("trust_root", "--trust-root"),
                            ("channel_state", "--channel-state"),
                            ("retained_state", "--retained-state")):
            command.extend([flag, str((lock_path.parent / item[field]).resolve())])
        response = subprocess.run(command, check=True, capture_output=True, text=True)
        report = json.loads(response.stdout, object_pairs_hook=unique_object)
        if (report.get("integrity_verified") is not True
                or report.get("root_hash") != item["root"]
                or report.get("policy", {}).get("permitted") is not True
                or digest_file(path) != item["sha256"]
                or digest_file(state_path) != state_digest):
            raise ValueError(f"{item['name']}: verification or identity failed")
        verified.append({"name": item["name"], "root": item["root"],
                         "sha256": item["sha256"]})
    return {"schema": "annpack-pilot-preflight-v1", "all_verified": True,
            "packs": verified,
            "scope": "Operator-controlled lock; verification at current time against supplied retained state. No state advancement or runtime enforcement."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lock", type=Path)
    parser.add_argument("--binary", default="annpack")
    args = parser.parse_args()
    print(json.dumps(verify_lock(args.lock.resolve(), args.binary), indent=2))
