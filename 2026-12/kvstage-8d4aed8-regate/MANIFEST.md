# Gate set `kvstage-8d4aed8-regate`: FAIL (2 of 6)

Published 2026-12-03 16:19:21 EST by axon-gatelogs. Tested sha(s): `8d4aed8`.

| job | name | verdict | host | GPU | driver | sha | binary | ran | log |
|---|---|---|---|---|---|---|---|---|---|
| 1203-062113-90c9 | kvstage-8d4aed8-md5 | PASS | bella | NVIDIA GeForce RTX 5070 Ti Laptop GPU | 620.70.06 | 8d4aed8 | bash | 12-03 09:44–09:50 | [log](1203-062113-90c9.log) |
| 1203-062445-812d | kvstage-8d4aed8-fast-dbg-cpu | PASS | bella | CPU only (bella; GPU hidden) | 620.70.06 | 8d4aed8 | axon-test-dbg-8d4aed8 | 12-03 09:50–10:04 | [log](1203-062445-812d.log) |
| 1203-062445-90e4 | kvstage-8d4aed8-fast-rel | PASS | bella | NVIDIA GeForce RTX 5070 Ti Laptop GPU | 620.70.06 | 8d4aed8 | axon-test-8d4aed8 | 12-03 10:04–11:03 | [log](1203-062445-90e4.log) |
| 1203-062446-7e6d | kvstage-8d4aed8-full-dbg | FAIL (rc 101) | bella | NVIDIA GeForce RTX 5070 Ti Laptop GPU | 620.70.06 | 8d4aed8 | axon-test-dbg-8d4aed8 | 12-03 13:31–16:16 | [log](1203-062446-7e6d.log) |
| 1203-062446-e075 | kvstage-8d4aed8-full-rel | FAIL (rc 101) | bella | NVIDIA GeForce RTX 5070 Ti Laptop GPU | 620.70.06 | 8d4aed8 | axon-test-8d4aed8 | 12-03 11:18–13:30 | [log](1203-062446-e075.log) |
| 1203-062446-2ae2 | kvstage-8d4aed8-fence | PASS | pod1 | NVIDIA GeForce RTX 4090 | 595.112.07 | 8d4aed8 | bash | 12-03 16:18–16:19 | [log](1203-062446-2ae2.log) |

Redactions: none.

Hardware records: [bella](hw-bella.txt), [pod1-12-03_16:18](hw-pod1-12-03_16:18.txt). Bella/avante/jade records are captured at upload time; pod records at pod setup (or from the pod's bootstrap log).
