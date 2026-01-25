import torch
import clip
from PIL import Image
import numpy as np
from typing import Dict, List, Tuple, Optional


class CLIPMatcher:
    def __init__(self, device="cpu"):
        self.device = device
        self.model, self.preprocess = clip.load("ViT-B/32", device=device)
        
        # 색상과 형태를 분리하기 위한 패턴
        self.colors = ["red", "blue", "green", "yellow", "orange", "purple", "pink", "gray", "white", "black"]
        self.shapes = ["cube", "cylinder", "sphere", "block"]
        
        # Target affordance prior (로봇 물리적 직관 반영)
        # block이 가장 안정적, sphere가 가장 불안정
        self.TARGET_PRIORITY = {
            "block": 1.0,
            "cube": 0.6,
            "cylinder": 0.5,
            "sphere": 0.3
        }
    
    def _parse_object_name(self, object_name: str) -> Tuple[Optional[str], Optional[str]]:
        """객체 이름에서 색상과 형태를 추출"""
        object_name_lower = object_name.lower()
        color = None
        shape = None
        
        for c in self.colors:
            if c in object_name_lower:
                color = c
                break
        
        for s in self.shapes:
            if s in object_name_lower:
                shape = s
                break
        
        return color, shape
    
    def _build_action_context_prompt(self, object_name: str, action_type: str) -> str:
        """행동 맥락을 포함한 프롬프트 생성"""
        if action_type == "pick":
            return f"the {object_name} that is being picked up"
        elif action_type == "place":
            return f"the object to be placed: {object_name}"
        elif action_type == "target":
            return f"the target object on which another object is placed: {object_name}"
        else:
            return object_name
    
    def _build_role_aware_prompt(self, object_name: str, prompt_type: str) -> str:
        """Role-aware 프롬프트 생성 (효과 큼)"""
        if prompt_type == "object":
            return f"the object to be picked up: {object_name}"
        elif prompt_type == "target":
            return f"the base object that another object is placed on: {object_name}"
        else:
            return object_name
    
    def _build_target_prompts(self, object_name: str) -> List[str]:
        """Instruction-aware target 프롬프트 생성 (여러 프롬프트 반환)"""
        return [
            f"the {object_name} that another object is placed on",
            f"a stable surface object: {object_name}",
            f"the base object {object_name}",
        ]

    def match(self, image_path: str, object_names: list[str], prompt_type: str = None) -> dict:
        """
        기본 매칭: 단순 객체 이름으로 매칭
        prompt_type: "object" 또는 "target" (role-aware prompt 사용)
        Returns similarity scores for each object name.
        """
        image = Image.open(image_path).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)

        # Role-aware prompt 사용
        if prompt_type in ["object", "target"]:
            prompts = [
                self._build_role_aware_prompt(name, prompt_type)
                for name in object_names
            ]
        else:
            prompts = object_names

        text_inputs = clip.tokenize(prompts).to(self.device)

        with torch.no_grad():
            image_features = self.model.encode_image(image_input)
            text_features = self.model.encode_text(text_inputs)

            image_features /= image_features.norm(dim=-1, keepdim=True)
            text_features /= text_features.norm(dim=-1, keepdim=True)

            similarities = (image_features @ text_features.T).squeeze(0)

        return {
            name: float(similarities[i])
            for i, name in enumerate(object_names)
        }
    
    def match_with_context(self, image_path: str, object_names: list[str], 
                          action_context: str = "pick", 
                          use_target_prior: bool = True) -> dict:
        """
        행동 맥락을 포함한 프롬프트로 매칭
        action_context: "pick", "place", "target"
        use_target_prior: target일 때 affordance prior 적용 여부
        """
        image = Image.open(image_path).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        
        # Target인 경우 instruction-aware 프롬프트 사용
        if action_context == "target":
            # 각 객체에 대해 여러 프롬프트 생성하고 평균
            all_scores = {}
            
            for obj_name in object_names:
                target_prompts = self._build_target_prompts(obj_name)
                # 모든 target 프롬프트에 대해 점수 계산
                prompt_scores = []
                
                for prompt in target_prompts:
                    text_inputs = clip.tokenize([prompt]).to(self.device)
                    
                    with torch.no_grad():
                        image_features = self.model.encode_image(image_input)
                        text_features = self.model.encode_text(text_inputs)
                        
                        image_features /= image_features.norm(dim=-1, keepdim=True)
                        text_features /= text_features.norm(dim=-1, keepdim=True)
                        
                        similarity = float((image_features @ text_features.T).squeeze(0))
                        prompt_scores.append(similarity)
                
                # 여러 프롬프트의 평균 점수
                avg_score = sum(prompt_scores) / len(prompt_scores)
                all_scores[obj_name] = avg_score
            
            # Target affordance prior 적용
            if use_target_prior:
                final_scores = {}
                for obj_name in object_names:
                    _, shape = self._parse_object_name(obj_name)
                    prior = self.TARGET_PRIORITY.get(shape, 0.5)  # 기본값 0.5
                    final_scores[obj_name] = all_scores[obj_name] * prior
                return final_scores
            else:
                return all_scores
        else:
            # Pick/Place인 경우 기존 방식
            context_prompts = [
                self._build_action_context_prompt(name, action_context)
                for name in object_names
            ]
            
            text_inputs = clip.tokenize(context_prompts).to(self.device)

            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                text_features = self.model.encode_text(text_inputs)

                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)

                similarities = (image_features @ text_features.T).squeeze(0)

            return {
                name: float(similarities[i])
                for i, name in enumerate(object_names)
            }
    
    def match_decomposed(self, image_path: str, object_names: list[str], 
                        color_weight: float = 0.6, shape_weight: float = 0.4) -> dict:
        """
        색상과 형태를 분리해서 매칭 후 가중합
        color_weight + shape_weight = 1.0 이어야 함
        """
        image = Image.open(image_path).convert("RGB")
        image_input = self.preprocess(image).unsqueeze(0).to(self.device)
        
        # 모든 객체의 색상과 형태 추출
        object_colors = {}
        object_shapes = {}
        all_colors = set()
        all_shapes = set()
        
        for obj_name in object_names:
            color, shape = self._parse_object_name(obj_name)
            object_colors[obj_name] = color
            object_shapes[obj_name] = shape
            if color:
                all_colors.add(color)
            if shape:
                all_shapes.add(shape)
        
        # 색상별 점수 계산 (한 번에)
        color_scores = {}
        if all_colors:
            for color in all_colors:
                color_prompt = f"a {color} object"
                text_inputs = clip.tokenize([color_prompt]).to(self.device)
                
                with torch.no_grad():
                    image_features = self.model.encode_image(image_input)
                    text_features = self.model.encode_text(text_inputs)
                    
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    text_features /= text_features.norm(dim=-1, keepdim=True)
                    
                    similarity = float((image_features @ text_features.T).squeeze(0))
                    
                    # 해당 색상을 가진 객체들에 점수 할당
                    for obj_name in object_names:
                        if object_colors[obj_name] == color:
                            if obj_name not in color_scores:
                                color_scores[obj_name] = 0.0
                            color_scores[obj_name] = similarity
        
        # 형태별 점수 계산 (한 번에)
        shape_scores = {}
        if all_shapes:
            for shape in all_shapes:
                shape_prompt = f"a {shape}"
                text_inputs = clip.tokenize([shape_prompt]).to(self.device)
                
                with torch.no_grad():
                    image_features = self.model.encode_image(image_input)
                    text_features = self.model.encode_text(text_inputs)
                    
                    image_features /= image_features.norm(dim=-1, keepdim=True)
                    text_features /= text_features.norm(dim=-1, keepdim=True)
                    
                    similarity = float((image_features @ text_features.T).squeeze(0))
                    
                    # 해당 형태를 가진 객체들에 점수 할당
                    for obj_name in object_names:
                        if object_shapes[obj_name] == shape:
                            if obj_name not in shape_scores:
                                shape_scores[obj_name] = 0.0
                            shape_scores[obj_name] = similarity
        
        # 가중합
        final_scores = {}
        for obj_name in object_names:
            color_score = color_scores.get(obj_name, 0.0)
            shape_score = shape_scores.get(obj_name, 0.0)
            final_scores[obj_name] = (
                color_weight * color_score + 
                shape_weight * shape_score
            )
        
        return final_scores
    
    def match_hybrid(self, image_path: str, object_names: list[str], 
                    action_context: str = "pick",
                    use_decomposed: bool = True,
                    decomposed_weight: float = 0.5,
                    color_weight: float = 0.6,
                    shape_weight: float = 0.4,
                    use_target_prior: bool = True) -> dict:
        """
        행동 맥락 프롬프트와 분해 매칭을 결합
        decomposed_weight: 분해 매칭의 가중치 (0~1)
        use_target_prior: target일 때 affordance prior 적용 여부
        """
        # 행동 맥락 매칭 (target인 경우 prior 포함)
        context_scores = self.match_with_context(
            image_path, object_names, action_context, 
            use_target_prior=use_target_prior
        )
        
        if use_decomposed:
            # 분해 매칭
            decomposed_scores = self.match_decomposed(
                image_path, object_names, 
                color_weight=color_weight, 
                shape_weight=shape_weight
            )
            
            # 최종 가중합
            final_scores = {}
            for obj_name in object_names:
                final_scores[obj_name] = (
                    (1 - decomposed_weight) * context_scores[obj_name] +
                    decomposed_weight * decomposed_scores[obj_name]
                )
            
            # Target인 경우 추가로 prior 적용 (이미 context_scores에 적용됨)
            # 하지만 decomposed_scores에도 적용할 수 있음
            if action_context == "target" and use_target_prior:
                for obj_name in object_names:
                    _, shape = self._parse_object_name(obj_name)
                    prior = self.TARGET_PRIORITY.get(shape, 0.5)
                    # decomposed 부분에도 prior 적용
                    final_scores[obj_name] = (
                        (1 - decomposed_weight) * context_scores[obj_name] +
                        decomposed_weight * decomposed_scores[obj_name] * prior
                    )
            
            return final_scores
        else:
            return context_scores

    def match_region_basic(
        self,
        image_path: str,
        region_map: Dict[str, List[int]],
        object_names: list[str],
        prompt_type: Optional[str] = None,
    ) -> dict:
        """
        Region-aware 매칭 (기본 버전).

        - region_map: 객체 이름 -> [x_min, y_min, x_max, y_max] 형태의 bounding box
        - object_names: 점수를 계산할 객체 이름 리스트
        - prompt_type: "object" 또는 "target"이면 role-aware 프롬프트 사용,
          그 외에는 원래 객체 이름을 그대로 사용.

        각 객체에 대해:
        1) 해당 bbox로 이미지를 crop
        2) crop된 region과 텍스트 프롬프트를 1:1로 매칭하여 similarity 계산

        bbox 정보가 없는 객체는 전체 이미지를 사용해 fallback 합니다.
        """
        image = Image.open(image_path).convert("RGB")
        scores: Dict[str, float] = {}

        for name in object_names:
            bbox = region_map.get(name)
            if not bbox or len(bbox) != 4:
                region_img = image
            else:
                left, top, right, bottom = bbox
                region_img = image.crop((left, top, right, bottom))

            image_input = self.preprocess(region_img).unsqueeze(0).to(self.device)

            if prompt_type in ("object", "target"):
                prompt = self._build_role_aware_prompt(name, prompt_type)
            else:
                prompt = name

            text_inputs = clip.tokenize([prompt]).to(self.device)

            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                text_features = self.model.encode_text(text_inputs)

                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)

                similarity = float((image_features @ text_features.T).squeeze(0))

            scores[name] = similarity

        return scores
