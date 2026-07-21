import torch
import json
import functools


class ObfuscationManager:
    def __init__(self, unet_model, obfuscation_map_path):
        self.unet = unet_model
        with open(obfuscation_map_path, 'r') as f:
            self.obfuscation_map = json.load(f)

        self.reverse_map = {v: k for k, v in self.obfuscation_map.items()}
        self.original_params = {}
        self.obfuscated_params = {}

        self._build_param_cache()
        self._patch_modules()

    def _build_param_cache(self):
        current_state = self.unet.state_dict()

        for name, param in current_state.items():
            self.obfuscated_params[name] = param.clone()

            if name in self.reverse_map:
                original_source = self.reverse_map[name]
                self.original_params[name] = current_state[original_source].clone()
            else:
                self.original_params[name] = param.clone()

    def _patch_modules(self):
        obfuscated_modules = set()
        for param_name in self.obfuscation_map.keys():
            module_path = '.'.join(param_name.split('.')[:-1])
            obfuscated_modules.add(module_path)

        for module_path in obfuscated_modules:
            if module_path:
                module = self.unet
                for attr in module_path.split('.'):
                    module = getattr(module, attr)

                original_forward = module.forward
                module.forward = self._create_wrapped_forward(module, original_forward, module_path)

    def _create_wrapped_forward(self, module, original_forward, module_path):
        @functools.wraps(original_forward)
        def wrapped_forward(*args, **kwargs):
            self._decrypt_module(module, module_path)
            try:
                result = original_forward(*args, **kwargs)
            finally:
                self._encrypt_module(module, module_path)
            return result
        return wrapped_forward

    def _decrypt_module(self, module, module_path):
        with torch.no_grad():
            for name, param in module.named_parameters():
                full_name = f"{module_path}.{name}"
                if full_name in self.original_params:
                    param.copy_(self.original_params[full_name])

    def _encrypt_module(self, module, module_path):
        with torch.no_grad():
            for name, param in module.named_parameters():
                full_name = f"{module_path}.{name}"
                if full_name in self.obfuscated_params:
                    param.copy_(self.obfuscated_params[full_name])

    def encrypt_all(self):
        state_dict = self.unet.state_dict()
        for name in state_dict.keys():
            if name in self.obfuscated_params:
                state_dict[name].copy_(self.obfuscated_params[name])

    def decrypt_all(self):
        state_dict = self.unet.state_dict()
        for name in state_dict.keys():
            if name in self.original_params:
                state_dict[name].copy_(self.original_params[name])

def apply_obfuscation_restore(pipeline, obfuscation_map_path="obfuscation_map.json"):
    manager = ObfuscationManager(pipeline.unet, obfuscation_map_path)

    pipeline.encrypt = manager.encrypt_all
    pipeline.decrypt = manager.decrypt_all

    return pipeline
