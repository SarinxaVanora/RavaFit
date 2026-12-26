#!/usr/bin/env python3
"""Package only exact reference SKLB redirects from redistribution-approved PMP archives."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

RACES = {f"{i:02d}01" for i in range(1, 19)}
BASE = re.compile(r"chara/human/c(\d{4})/skeleton/base/b0001/skl_c\1b0001\.sklb", re.I)

def sha(data):
    return hashlib.sha256(data).hexdigest().upper()

def normal(path):
    result = path.replace("\\", "/")
    if result.startswith("/") or ":" in result or any(part in (".", "..") for part in result.split("/")):
        raise ValueError("Unsafe source path")
    return result

def maps(node):
    result = {}
    for key, path in node.get("Files", {}).items():
        match = BASE.fullmatch(normal(key))
        if match and match[1] in RACES:
            if match[1] in result:
                raise ValueError("Duplicate base skeleton")
            result[match[1]] = normal(path)
    return result

def collect(source, variants, blobs, credits):
    with zipfile.ZipFile(source) as z:
        paths = {}
        for entry in z.infolist():
            name = normal(entry.filename)
            if not entry.is_dir():
                if name.lower() in paths:
                    raise ValueError("Duplicate archive path")
                paths[name.lower()] = entry
        def load(name):
            return json.loads(z.read(paths[name.lower()]).decode("utf-8-sig"))
        meta = load("meta.json")
        package = meta.get("Name", source.stem)
        version = meta.get("Version", "")
        pack_hash = sha(source.read_bytes())
        credits.append({"package": package, "version": version, "author": meta.get("Author", ""), "sourceSha256": pack_hash})
        default = maps(meta["DefaultData"]) if "DefaultData" in meta else maps(load("default_mod.json")) if "default_mod.json" in paths else {}
        def add(option, key, mapping):
            if not mapping:
                return
            hashes, aliases = {}, {}
            for race, relative in sorted(mapping.items()):
                data = z.read(paths[relative.lower()])
                if not 16 <= len(data) <= 16*1024*1024 or data[:4] != b"blks":
                    raise ValueError("Bad SKLB")
                offset = int.from_bytes(data[10:12], "little") if data[6:8] == b"21" else int.from_bytes(data[12:16], "little", signed=True)
                if not 12 <= offset < len(data)-8 or (data[offset:offset+8] != bytes.fromhex("1e0db0cacefa11d0") and data[offset+4:offset+8] != b"TAG0"):
                    raise ValueError("Bad Havok payload")
                digest = sha(data)
                blobs.setdefault(digest, data)
                if data[:8]==b"blks0031":
                    header=f"{int.from_bytes(data[20:24], 'little', signed=True):04d}"
                    if header != race and header in RACES:
                        aliases[race]=header
                hashes[race] = digest
            variants.append({"Id":sha((pack_hash+"|"+key).encode()),"Name":f"{package} · {option}","Package":package,"Version":version,"RaceHashes":hashes,"HeaderRaceAliases":aliases})
        add("Default","default",default)
        def group(node,key):
            for index, option in enumerate(node.get("Options", [])):
                override=maps(option)
                if override:
                    add(f'{node.get("Name",key)} / {option.get("Name",f"Option {index+1}")}',f"{key}:{index}",default|override)
        if isinstance(meta.get("Groups"),list):
            for index, node in enumerate(meta["Groups"]):
                group(node,f"meta:{index}")
        else:
            for entry in sorted(paths.values(),key=lambda e:e.filename.lower()):
                name=normal(entry.filename)
                if name.lower().startswith("group_") and "/" not in name and name.lower().endswith(".json"):
                    group(load(name),name)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("archives",nargs="+",type=Path)
    args=parser.parse_args()
    variants, blobs, credits=[],{},[]
    for source in args.archives:
        collect(source,variants,blobs,credits)
    if not variants or len({v["Id"] for v in variants})!=len(variants):
        raise ValueError("Missing or duplicate variants")
    def write(z,name,data):
        info=zipfile.ZipInfo(name, (1980,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
        z.writestr(info,data,compresslevel=9)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(args.output,"w") as z:
        write(z,"catalogue.json",json.dumps({"Schema":1,"Variants":variants,"Credits":credits},ensure_ascii=False,separators=(",",":")).encode())
        for digest,data in sorted(blobs.items()):
            write(z,digest+".sklb",data)
    print(f"{len(variants)} variants, {sum(len(v['RaceHashes']) for v in variants)} race redirects, {len(blobs)} unique SKLBs, {args.output.stat().st_size} bytes")
if __name__=="__main__": main()
