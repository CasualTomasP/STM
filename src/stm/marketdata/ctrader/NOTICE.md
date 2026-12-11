# cTrader Open API wire definitions

`pb.py` follows the message and payload-type definitions of https://github.com/spotware/openapi-proto-messages
(MIT licence). It builds the protobuf classes from field descriptors at import time instead of shipping the generated
`_pb2` files, because they could not be downloaded when this was written. To use the upstream generated modules,
drop them next to `pb.py`, keep the `M` / `BY_TYPE` / `PT` names, and copy the upstream `LICENSE` file into this folder.
