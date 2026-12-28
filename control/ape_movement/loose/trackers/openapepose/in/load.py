import importlib.util
s=importlib.util.spec_from_file_location('m','control/wbc/worldmodel/ape_pose.py'); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); n=m.Model('.cache/work/worldmodel/openapepose/w48.safetensors'); print('weights fit the network', sum(p.numel() for p in n.parameters()))
