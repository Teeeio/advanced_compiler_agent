"""Only change the default contiguous result placement for the two short inputs."""
from hashlib import sha256
import json


def place(source,identity):
    old=b"            out = x.new_empty(rows)"
    assert source.count(old)==1
    new=b"""            # Split small output writers across a 512-byte boundary.
            if rows <= 128:
                begin = 256 - rows // 2
                out = x.new_empty(begin+rows)[begin:]
            else:
                out = x.new_empty(rows)"""
    source=source.replace(old,new)
    spec=json.loads(identity)
    spec["source_sha256"]=sha256(source).hexdigest()
    return source,json.dumps(spec,indent=2).encode()
