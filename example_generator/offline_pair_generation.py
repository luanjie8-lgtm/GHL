import logging
import math
import random
import numpy as np
import torch


def sample_negative_report(masterIdByBugId, bugId, bugIdList):
    masterId = masterIdByBugId[bugId]
    current = bugIdList[random.randint(0, len(bugIdList) - 1)]
    currentMasterId = masterIdByBugId[current]

    if masterId == currentMasterId:
        return None

    return current


class BasicGenerator(object):

    def __init__(self, bugIdList, randomAnchor):
        self.possibleAnchors = None
        self.bugIdList = bugIdList
        self.randomAnchor = randomAnchor

    def setPossibleAnchors(self, pairsWithId):
        if self.randomAnchor:
            self.possibleAnchors = self.bugIdList
        else:
            if not self.possibleAnchors:
                possibleAnchors = set()

                for anchorId, candId, label in pairsWithId:
                    if label > 0:
                        possibleAnchors.add(anchorId)
                        possibleAnchors.add(candId)

                self.possibleAnchors = list(possibleAnchors)


class RandomGenerator(BasicGenerator):

    def __init__(self, preprocessor, collate, rate, bugIdList, masterIdByBugId, randomAnchor=True):
        super(RandomGenerator, self).__init__(bugIdList, randomAnchor)
        self.logger = logging.getLogger(__name__)
        self.preprocessor = preprocessor
        self.collate = collate
        self.rate = rate
        self.masterIdByBugId = masterIdByBugId

    def generatePairs(self, model, loss, posPairs, pairsWithId):
        negatives = []

        self.setPossibleAnchors(pairsWithId)

        for posPair in range(len(posPairs)):
            for _ in range(self.rate):
                anchorId = self.possibleAnchors[random.randint(0, len(self.possibleAnchors) - 1)]
                anchorIn = self.preprocessor.extract(anchorId)
                negId = self.sampleNegativeExample(anchorId)

                negatives.append((anchorIn, self.preprocessor.extract(negId), 0))

        return posPairs, negatives

    def generateTriplets(self, model, tripletLoss, posPairs):
        """
        Given a positive pair, the class generates the new examples.
        :param model:
        :param tripletLoss:
        :param posPairs:
        :return:
        """
        triplets = []

        for (anchor, pos) in posPairs:
            anchorId, anchorIn = anchor
            posId, posIn = pos

            for _ in range(self.rate):
                negId = self.sampleNegativeExample(anchorId)

                triplets.append((anchorIn, posIn, self.preprocessor.extract(negId)))

        return triplets

    def sampleAnchor(self, k):
        return [self.possibleAnchors[random.randint(0, len(self.possibleAnchors) - 1)] for _ in range(k)]

    def sampleNegativeExample(self, bugId):
        masterId = self.masterIdByBugId[bugId]
        currentMasterId = masterId
        current = None

        while masterId == currentMasterId:
            current = self.bugIdList[random.randint(0, len(self.bugIdList) - 1)]
            currentMasterId = self.masterIdByBugId[current]

        return current

class NonNegativeRandomGenerator(RandomGenerator):
    """
    Generate the negative pairs which the nn loss is bigger than alpha.
    Enhanced with hard negative mining for better MAP and RR@K performance.
    """

    def __init__(self, preprocessor, collate, rate, bugIdList, masterIdByBugId, nTries, device, randomAnchor=True, silence=False, decimals=3,
                 enable_hard_mining=False, hard_negative_ratio=0.7, similarity_threshold_low=0.3, similarity_threshold_high=0.7,
                 enable_hierarchical_mining=False, hierarchical_ratios=None, hierarchical_thresholds=None, level_specific_strategies=None):
        """
        Initialize with hard negative mining capabilities
        
        Args:
            enable_hard_mining: Whether to enable hard negative mining
            hard_negative_ratio: Fraction of hard negatives (0.0-1.0)
            similarity_threshold_low: Lower similarity threshold
            similarity_threshold_high: Upper similarity threshold
            enable_hierarchical_mining: Whether to enable hierarchical hard negative mining
            hierarchical_ratios: Per-level ratio configuration
            hierarchical_thresholds: Per-level threshold configuration
            level_specific_strategies: Per-level strategy configuration
        """
        super(NonNegativeRandomGenerator, self).__init__(preprocessor, collate, rate, bugIdList, masterIdByBugId, randomAnchor)
        self.nTries = nTries
        self.silence = silence
        self.decimals = decimals
        self.device = device
        
        # Hard negative mining parameters
        self.enable_hard_mining = enable_hard_mining
        self.hard_negative_ratio = hard_negative_ratio
        self.similarity_threshold_low = similarity_threshold_low
        self.similarity_threshold_high = similarity_threshold_high
        # Light tolerance margin to avoid strict thresholds causing zero hits for long runs (tune down or disable as needed)
        self.fallback_margin = 0.05
        
        # Hierarchical hard negative mining parameters
        self.enable_hierarchical_mining = enable_hierarchical_mining
        self.hierarchical_ratios = hierarchical_ratios or {
            "level1_ratio": 0.3,
            "level2_ratio": 0.3, 
            "level3_ratio": 0.1
        }
        self.hierarchical_thresholds = hierarchical_thresholds or {
            "level1": {"low": 0.1, "high": 0.4},
            "level2": {"low": 0.4, "high": 0.7},
            "level3": {"low": 0.7, "high": 0.9}
        }
        self.level_specific_strategies = level_specific_strategies or {
            "level1": "semantic_similarity",
            "level2": "structural_similarity",
            "level3": "keyword_overlap"
        }
        

        
        # Hard negative cache (bug_id, similarity_score, features)
        self.hard_negative_cache = {}
        self.cache_size = 1000
        
        # Statistics
        self.stats = {
            'total_generated': 0,
            'hard_negatives_used': 0,
            'random_negatives_used': 0,
            'cache_hits': 0,
            'hierarchical_stats': {
                'level1_count': 0,
                'level2_count': 0,
                'level3_count': 0,
                'level1_success_rate': 0.0,
                'level2_success_rate': 0.0,
                'level3_success_rate': 0.0
            }
        }
        
        if enable_hard_mining:
            self.logger.info(f"Hard negative mining enabled with ratio={hard_negative_ratio}, "
                           f"thresholds=[{similarity_threshold_low}, {similarity_threshold_high}]")
        
        if enable_hierarchical_mining:
            self.logger.info(f"Hierarchical hard negative mining enabled with ratios={self.hierarchical_ratios}, "
                           f"thresholds={self.hierarchical_thresholds}, strategies={self.level_specific_strategies}")
        


    def generatePairs(self, model, loss, posPairs, pairsWithId):
        negativePairs = []

        self.setPossibleAnchors(pairsWithId)

        for i in range(self.nTries):
            if not self.silence:
                self.logger.info("==> Try {}".format(i + 1))

            for _ in range(self.rate):
                anchors = self.sampleAnchor(len(posPairs))

                for negPair in self.generateExamples(model, loss, anchors):
                    negativePairs.append(negPair)

                    if len(negativePairs) == len(posPairs) * self.rate:
                        return posPairs, negativePairs

            if not self.silence:
                self.logger.info("==> Try {} - we still have to generate {} good pairs.".format(
                    i + 1, len(posPairs) * self.rate - len(negativePairs)))

        missing_negative = len(posPairs) * self.rate - len(negativePairs)

        if missing_negative > 0:
            self.logger.info(
                "We generated a number of negative pairs (%d) that was insufficient to maintain the same rate." % (
                    len(negativePairs)))
            nPosPairs = int(len(negativePairs) / float(self.rate))
            self.logger.info("Randomly select %d positive pairs to maintain the rate." % (nPosPairs))
            posPairs = random.sample(posPairs, nPosPairs)

        return posPairs, negativePairs

    def generateTriplets(self, model, tripletLoss, posPairs):
        """
        Given a positive pair, the class generates the new examples.
        :param model:
        :param loss:
        :param posPairs:
        :return:
        """
        triplets = []

        for i in range(self.nTries):
            self.logger.info("==> Try {}".format(i + 1))
            for _ in range(self.rate):
                for newTriplet in self.generateExamples(model, tripletLoss, posPairs):
                    triplets.append(newTriplet)

                    if len(triplets) == len(posPairs) * self.rate:
                        return triplets

            self.logger.info("==> Try {} - we still have to generate {} good pairs.".format(
                i + 1, len(posPairs) * self.rate - len(triplets)))

        if len(triplets) < len(posPairs) * self.rate:
            self.logger.info(
                "We generated a number of new triplets (%d) that was insufficient to maintain the same rate." % (
                    len(triplets)))

        return triplets

    def generateExamples(self, model, lossFun, anchors):
        batchSize = 128
        negatives = []
        nIteration = math.ceil(len(anchors) / float(batchSize))
        decimals = self.decimals

        model.eval()

        with torch.no_grad():
            for it in range(nIteration):
                batch = []
                bugIds = []

                for anchor in anchors[it * batchSize: (it + 1) * batchSize]:
                    if isinstance(anchor, (list, tuple)):
                        anchorId, anchorEmb = anchor[0]
                        posId, posEmb = anchor[1]

                        # Use hard negative mining
                        if self.enable_hard_mining and random.random() < self.hard_negative_ratio:
                            negId, negEmb, is_hard = self._getHardNegative(anchorId, anchorEmb, posEmb)
                            if is_hard:
                                self.logger.info(f"🔍 HARD NEGATIVE SELECTED for anchor {anchorId} -> neg {negId}")
                        else:
                            negId = self.sampleNegativeExample(anchorId)
                            negEmb = self.preprocessor.extract(negId)
                            is_hard = False

                        # Update statistics
                        if is_hard:
                            self.stats['hard_negatives_used'] += 1
                        else:
                            self.stats['random_negatives_used'] += 1

                        bugIds.append((anchorId, posId, negId))
                        batch.append((anchorEmb, posEmb, negEmb))
                    else:
                        anchorId = anchor
                        anchorEmb = self.preprocessor.extract(anchorId)
                        
                        # Use hard negative mining
                        if self.enable_hard_mining and random.random() < self.hard_negative_ratio:
                            negId, negEmb, is_hard = self._getHardNegative(anchorId, anchorEmb, None)
                            if is_hard:
                                self.logger.info(f"🔍 HARD NEGATIVE SELECTED for anchor {anchorId} -> neg {negId}")
                        else:
                            negId = self.sampleNegativeExample(anchorId)
                            negEmb = self.preprocessor.extract(negId)
                            is_hard = False

                        # Update statistics
                        if is_hard:
                            self.stats['hard_negatives_used'] += 1
                        else:
                            self.stats['random_negatives_used'] += 1

                        bugIds.append((anchorId, negId))
                        batch.append((anchorEmb, negEmb, 0.0))

                x = self.collate.collate(batch)
                input, target = self.collate.to(x, self.device)
                output = model(*input)

                lossValue = lossFun(output, target).flatten()
                lossValues, idxs = torch.sort(lossValue, descending=True)

                lossValues = lossValues.data.cpu().numpy().flatten()
                idxs = idxs.data.cpu().numpy().flatten()

                for idx, lossValue in zip(idxs, lossValues):
                    if np.around(lossValue, decimals=decimals) > 0.0:
                        # Update hard negative cache
                        if self.enable_hard_mining:
                            self._updateHardNegativeCache(batch[idx], lossValue)
                            
                            # Log statistics every 50 samples
                            total_used = self.stats['hard_negatives_used'] + self.stats['random_negatives_used']
                            if total_used > 0 and total_used % 50 == 0:
                                hard_ratio = self.stats['hard_negatives_used'] / total_used
                                self.logger.info(f"📊 HARD NEGATIVE MINING PROGRESS: {self.stats['hard_negatives_used']}/{total_used} ({hard_ratio:.1%}) | Cache hits: {self.stats['cache_hits']}")
                        
                        yield batch[idx]
                
                # Log hard negative mining stats at end of batch
                if self.enable_hard_mining and it == nIteration - 1:  # last iteration
                    total_used = self.stats['hard_negatives_used'] + self.stats['random_negatives_used']
                    if total_used > 0:
                        hard_ratio = self.stats['hard_negatives_used'] / total_used
                        self.logger.info(f"🎯 BATCH HARD NEGATIVE MINING SUMMARY:")
                        self.logger.info(f"   📊 Total negatives used: {total_used}")
                        self.logger.info(f"   🔍 Hard negatives: {self.stats['hard_negatives_used']} ({hard_ratio:.1%})")
                        self.logger.info(f"   🎲 Random negatives: {self.stats['random_negatives_used']}")
                        self.logger.info(f"   💾 Cache hits: {self.stats['cache_hits']}")
                        
                                                        # Log hierarchical hard negative statistics
                        if self.enable_hierarchical_mining:
                            hierarchical_stats = self.stats['hierarchical_stats']
                            self.logger.info(f"🏗️ HIERARCHICAL MINING STATS:")
                            self.logger.info(f"   🎯 Level 1 (Semantic): {hierarchical_stats['level1_count']} | Success Rate: {hierarchical_stats['level1_success_rate']:.1%}")
                            self.logger.info(f"   🎯 Level 2 (Structural): {hierarchical_stats['level2_count']} | Success Rate: {hierarchical_stats['level2_success_rate']:.1%}")
                            self.logger.info(f"   🎯 Level 3 (Keyword): {hierarchical_stats['level3_count']} | Success Rate: {hierarchical_stats['level3_success_rate']:.1%}")

    def _getHardNegative(self, anchorId, anchorEmb, posEmb=None):
        """
        Get a hard negative sample.

        Args:
            anchorId: Anchor bug ID
            anchorEmb: Anchor features
            posEmb: Positive sample features (if any)

        Returns:
            negId: Negative sample ID
            negEmb: Negative sample features
            is_hard: Whether a hard negative was used
        """
        
        # If hierarchical hard negative mining is enabled, use hierarchical strategy
        if self.enable_hierarchical_mining:
            return self._getHierarchicalHardNegative(anchorId, anchorEmb, posEmb)
        
        # Otherwise use the original hard negative mining strategy
        self.logger.info(f"🔍 Looking for hard negative for anchor {anchorId}")
        
        # Try cache first
        if anchorId in self.hard_negative_cache:
            cache_entry = self.hard_negative_cache[anchorId]
            negId, similarity_score, negEmb = cache_entry
            
            self.logger.info(f"🎯 Found cached hard negative: {anchorId} -> {negId} (similarity: {similarity_score:.3f})")
            
            # Check if still valid
            if self._isValidNegative(anchorId, negId):
                self.stats['cache_hits'] += 1
                self.logger.info(f"✅ Using cached hard negative: {anchorId} -> {negId}")
                return negId, negEmb, True
            else:
                self.logger.info(f"❌ Cached negative is no longer valid for {anchorId}")
        
        # If not in cache, generate a new hard negative
        self.logger.info(f"🔄 Generating new hard negative for anchor {anchorId}")
        return self._generateNewHardNegative(anchorId, anchorEmb, posEmb)

    def _generateNewHardNegative(self, anchorId, anchorEmb, posEmb=None):
        """
        Generate a new hard negative sample.

        Args:
            anchorId: Anchor bug ID
            anchorEmb: Anchor features
            posEmb: Positive sample features

        Returns:
            negId: Negative sample ID
            negEmb: Negative sample features
            is_hard: Whether a hard negative was produced
        """
        # Generate multiple candidate negatives
        candidates = []
        max_candidates = 10  # cap candidates for efficiency
        
        self.logger.info(f"🔄 Generating {max_candidates} candidates for anchor {anchorId}")
        
        for i in range(max_candidates):
            negId = self.sampleNegativeExample(anchorId)
            if negId not in [c[0] for c in candidates]:  # avoid duplicates
                negEmb = self.preprocessor.extract(negId)
                candidates.append((negId, negEmb))
                self.logger.info(f"  📝 Candidate {i+1}: {anchorId} -> {negId}")
        
        if not candidates:
            # No candidates: fall back to random negative
            self.logger.info(f"⚠️ No candidates generated for {anchorId}, using random negative")
            negId = self.sampleNegativeExample(anchorId)
            negEmb = self.preprocessor.extract(negId)
            return negId, negEmb, False
        
        self.logger.info(f"🔍 Computing similarities for {len(candidates)} candidates")
        
        # Compute similarity for all candidates (simple feature-based distance)
        similarities = []
        for negId, negEmb in candidates:
            if posEmb is not None:
                # With positive: similarity gap between anchor-pos and anchor-neg
                sim_anchor_pos = self._computeFeatureSimilarity(anchorEmb, posEmb)
                sim_anchor_neg = self._computeFeatureSimilarity(anchorEmb, negEmb)
                # Smaller gap means harder negative
                similarity_diff = abs(sim_anchor_pos - sim_anchor_neg)
                similarities.append((similarity_diff, negId, negEmb))
                self.logger.info(f"  📊 {anchorId} vs {negId}: pos_sim={sim_anchor_pos:.3f}, neg_sim={sim_anchor_neg:.3f}, diff={similarity_diff:.3f}")
            else:
                # No positive: use anchor-neg similarity directly
                sim_anchor_neg = self._computeFeatureSimilarity(anchorEmb, negEmb)
                similarities.append((sim_anchor_neg, negId, negEmb))
                self.logger.info(f"  📊 {anchorId} vs {negId}: similarity={sim_anchor_neg:.3f}")
        
        # Pick the hardest negative
        if posEmb is not None:
            # Smallest similarity gap
            similarities.sort(key=lambda x: x[0])
            self.logger.info(f"🎯 Selecting candidate with smallest similarity difference")
        else:
            # Highest similarity
            similarities.sort(key=lambda x: x[0], reverse=True)
            self.logger.info(f"🎯 Selecting candidate with highest similarity")
        
        best_negId, best_negEmb = similarities[0][1], similarities[0][2]
        best_similarity = similarities[0][0]
        
        self.logger.info(f"🏆 Best candidate: {anchorId} -> {best_negId} (score: {best_similarity:.3f})")
        
        # Decide if this is a hard negative
        is_hard_negative = False
        if posEmb is not None:
            # With positive: judge by similarity gap
            is_hard_negative = best_similarity < 0.3  # gap < 0.3 counts as hard
            self.logger.info(f"🔍 Hard negative check: diff={best_similarity:.3f} < 0.3? {is_hard_negative}")
        else:
            # No positive: judge by absolute similarity; include light tolerance band
            hard_by_range = (self.similarity_threshold_low <= best_similarity <= self.similarity_threshold_high)
            hard_by_fallback = (self.similarity_threshold_low - self.fallback_margin <= best_similarity <= self.similarity_threshold_high + self.fallback_margin)
            is_hard_negative = hard_by_range or hard_by_fallback
            self.logger.info(f"🔍 Hard negative check: in_range={hard_by_range}, in_fallback={hard_by_fallback} | sim={best_similarity:.3f}, range=[{self.similarity_threshold_low},{self.similarity_threshold_high}], margin={self.fallback_margin}")
        
        # If hard negative, add to cache
        if is_hard_negative:
            if posEmb is not None:
                # Use anchor-neg similarity as cache score
                cache_score = self._computeFeatureSimilarity(anchorEmb, best_negEmb)
            else:
                cache_score = best_similarity
            
            self._addToHardNegativeCache(anchorId, best_negId, cache_score, best_negEmb)
            # Count newly generated hard negatives
            self.stats['total_generated'] += 1
            self.logger.info(f"💾 Added to cache: {anchorId} -> {best_negId} (score: {cache_score:.3f})")
        else:
            self.logger.info(f"❌ Not a hard negative: {anchorId} -> {best_negId}")
        
        return best_negId, best_negEmb, is_hard_negative

    def _computeFeatureSimilarity(self, emb1, emb2):
        """
        Compute similarity between two feature vectors.

        Args:
            emb1: First feature vector
            emb2: Second feature vector

        Returns:
            similarity: Similarity score
        """
        try:
            # Safer handling for nested feature structures
            def extract_numeric_features(feature):
                """Recursively extract numeric features"""
                if isinstance(feature, torch.Tensor):
                    return feature.cpu().numpy().flatten()
                elif isinstance(feature, np.ndarray):
                    return feature.flatten()
                elif isinstance(feature, list):
                    # Recurse into list elements
                    numeric_features = []
                    for item in feature:
                        if isinstance(item, (int, float)):
                            numeric_features.append(item)
                        elif isinstance(item, (list, tuple)):
                            numeric_features.extend(extract_numeric_features(item))
                        elif isinstance(item, (torch.Tensor, np.ndarray)):
                            numeric_features.extend(extract_numeric_features(item))
                    return np.array(numeric_features)
                elif isinstance(feature, (int, float)):
                    return np.array([feature])
                else:
                    # Unhandled type: default value
                    return np.array([0.0])
            
            # Extract numeric features
            emb1_numeric = extract_numeric_features(emb1)
            emb2_numeric = extract_numeric_features(emb2)
            
            # Align lengths (use shorter length)
            min_length = min(len(emb1_numeric), len(emb2_numeric))
            if min_length == 0:
                return 0.5
            
            emb1_numeric = emb1_numeric[:min_length]
            emb2_numeric = emb2_numeric[:min_length]
            
            # Cosine similarity
            dot_product = np.dot(emb1_numeric, emb2_numeric)
            norm1 = np.linalg.norm(emb1_numeric)
            norm2 = np.linalg.norm(emb2_numeric)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(similarity)
            
        except Exception as e:
            self.logger.warning(f"Error computing similarity: {e}")
            return 0.5

    def _addToHardNegativeCache(self, anchorId, negId, similarity_score, negEmb):
        """
        Add a hard negative to the cache.

        Args:
            anchorId: Anchor bug ID
            negId: Negative bug ID
            similarity_score: Similarity score
            negEmb: Negative features
        """
        # Enforce cache size limit
        if len(self.hard_negative_cache) >= self.cache_size:
            # Evict lowest-similarity entry
            min_score_key = min(self.hard_negative_cache.keys(), 
                              key=lambda k: self.hard_negative_cache[k][1])
            del self.hard_negative_cache[min_score_key]
        
        self.hard_negative_cache[anchorId] = (negId, similarity_score, negEmb)

    def _updateHardNegativeCache(self, sample, loss_value):
        """
        Update hard negative cache based on loss.

        Args:
            sample: Sample batch entry
            loss_value: Loss value
        """
        if not self.enable_hard_mining:
            return
        
        # High loss suggests a harder negative; could be added to cache
        if loss_value > 0.5:  # threshold is tunable
            # Placeholder: extend with cache-update logic if needed
            pass

    def _isValidNegative(self, anchorId, negId):
        """
        Check whether the negative is valid (not in the same master set).

        Args:
            anchorId: Anchor bug ID
            negId: Negative bug ID

        Returns:
            is_valid: True if valid
        """
        try:
            anchorMasterId = self.masterIdByBugId.get(anchorId)
            negMasterId = self.masterIdByBugId.get(negId)
            
            if anchorMasterId is None or negMasterId is None:
                return False
            
            return anchorMasterId != negMasterId
        except Exception:
            return False

    def _getHierarchicalHardNegative(self, anchorId, anchorEmb, posEmb=None):
        """
        Hierarchical hard negative mining.

        Args:
            anchorId: Anchor bug ID
            anchorEmb: Anchor features
            posEmb: Positive sample features

        Returns:
            negId: Negative sample ID
            negEmb: Negative sample features
            is_hard: Whether a hard negative was used
        """
        self.logger.info(f"🔍 Hierarchical hard negative mining for anchor {anchorId}")
        
        # Pick level by configured ratios
        level = self._selectHierarchicalLevel()
        self.logger.info(f"📊 Selected level {level} for anchor {anchorId}")
        self.logger.info(f"📊 Hierarchical ratios: {self.hierarchical_ratios}")
        self.logger.info(f"📊 Hierarchical thresholds: {self.hierarchical_thresholds}")
        
        # Fetch hard negative per level strategy
        if level == 1:
            negId, negEmb, is_hard = self._getLevel1HardNegative(anchorId, anchorEmb, posEmb)
            if is_hard:
                self.stats['hierarchical_stats']['level1_count'] += 1
            return negId, negEmb, is_hard
        elif level == 2:
            negId, negEmb, is_hard = self._getLevel2HardNegative(anchorId, anchorEmb, posEmb)
            if is_hard:
                self.stats['hierarchical_stats']['level2_count'] += 1
            return negId, negEmb, is_hard
        elif level == 3:
            negId, negEmb, is_hard = self._getLevel3HardNegative(anchorId, anchorEmb, posEmb)
            if is_hard:
                self.stats['hierarchical_stats']['level3_count'] += 1
            return negId, negEmb, is_hard
        else:
            # Default: random negative
            negId = self.sampleNegativeExample(anchorId)
            negEmb = self.preprocessor.extract(anchorId)
            return negId, negEmb, False

    def _selectHierarchicalLevel(self):
        """
        Choose a hierarchy level from configured ratios.

        Returns:
            level: Selected level (1, 2, 3)
        """
        rand = random.random()
        cumulative = 0.0
        
        self.logger.info(f"🎲 Random value: {rand:.3f}")
        
        for level, ratio in self.hierarchical_ratios.items():
            cumulative += ratio
            self.logger.info(f"📊 Level: {level}, ratio: {ratio}, cumulative: {cumulative:.3f}")
            if rand <= cumulative:
                # Parse level number after "level" in keys like "level1_ratio"
                if level.startswith("level"):
                    try:
                        # Digits immediately after "level"
                        level_num = int(level[5:].split('_')[0])
                        self.logger.info(f"✅ Selected level {level_num} from '{level}'")
                        return level_num
                    except (ValueError, IndexError):
                        # Parse failure: default to level 1
                        self.logger.warning(f"Failed to parse level from '{level}', using default level 1")
                        return 1
                else:
                    # Key does not start with "level"
                    self.logger.warning(f"Unexpected level format: '{level}', using default level 1")
                    return 1
        
        self.logger.info(f"⚠️ No level selected, using default level 1")
        return 1  # default level 1

    def _getLevel1HardNegative(self, anchorId, anchorEmb, posEmb=None):
        """
        Level 1: Hard negatives that are semantically similar but from different classes.

        Args:
            anchorId: Anchor bug ID
            anchorEmb: Anchor features
            posEmb: Positive sample features

        Returns:
            negId: Negative sample ID
            negEmb: Negative sample features
            is_hard: Whether a hard negative was used
        """
        self.logger.info(f"🎯 Level 1: Semantic similarity mining for {anchorId}")
        
        # Build candidate negatives
        candidates = self._generateCandidates(anchorId, max_candidates=15)
        if not candidates:
            return self._fallbackToRandom(anchorId)
        
        # Semantic similarity scores
        semantic_scores = []
        for negId, negEmb in candidates:
            semantic_score = self._computeSemanticSimilarity(anchorEmb, negEmb)
            if self.hierarchical_thresholds["level1"]["low"] <= semantic_score <= self.hierarchical_thresholds["level1"]["high"]:
                semantic_scores.append((semantic_score, negId, negEmb))
        
        if not semantic_scores:
            self.logger.info(f"⚠️ No Level 1 candidates found for {anchorId}, falling back to random")
            return self._fallbackToRandom(anchorId)
        
        # Hardest negative: highest semantic similarity among valid candidates
        semantic_scores.sort(key=lambda x: x[0], reverse=True)
        best_negId, best_negEmb = semantic_scores[0][1], semantic_scores[0][2]
        best_score = semantic_scores[0][0]
        
        self.logger.info(f"🏆 Level 1 best candidate: {anchorId} -> {best_negId} (semantic_score: {best_score:.3f})")
        
        # Add to cache
        self._addToHardNegativeCache(anchorId, best_negId, best_score, best_negEmb)
        
        return best_negId, best_negEmb, True

    def _getLevel2HardNegative(self, anchorId, anchorEmb, posEmb=None):
        """
        Level 2: Hard negatives that are structurally similar but differ in content.

        Args:
            anchorId: Anchor bug ID
            anchorEmb: Anchor features
            posEmb: Positive sample features

        Returns:
            negId: Negative sample ID
            negEmb: Negative sample features
            is_hard: Whether a hard negative was used
        """
        self.logger.info(f"🎯 Level 2: Structural similarity mining for {anchorId}")
        
        # Build candidate negatives
        candidates = self._generateCandidates(anchorId, max_candidates=15)
        if not candidates:
            return self._fallbackToRandom(anchorId)
        
        # Structural similarity scores
        structural_scores = []
        for negId, negEmb in candidates:
            structural_score = self._computeStructuralSimilarity(anchorEmb, negEmb)
            if self.hierarchical_thresholds["level2"]["low"] <= structural_score <= self.hierarchical_thresholds["level2"]["high"]:
                structural_scores.append((structural_score, negId, negEmb))
        
        if not structural_scores:
            self.logger.info(f"⚠️ No Level 2 candidates found for {anchorId}, falling back to random")
            return self._fallbackToRandom(anchorId)
        
        # Hardest negative: highest structural similarity
        structural_scores.sort(key=lambda x: x[0], reverse=True)
        best_negId, best_negEmb = structural_scores[0][1], structural_scores[0][2]
        best_score = structural_scores[0][0]
        
        self.logger.info(f"🏆 Level 2 best candidate: {anchorId} -> {best_negId} (structural_score: {best_score:.3f})")
        
        # Add to cache
        self._addToHardNegativeCache(anchorId, best_negId, best_score, best_negEmb)
        
        return best_negId, best_negEmb, True

    def _getLevel3HardNegative(self, anchorId, anchorEmb, posEmb=None):
        """
        Level 3: Hard negatives with keyword overlap but different semantics.

        Args:
            anchorId: Anchor bug ID
            anchorEmb: Anchor features
            posEmb: Positive sample features

        Returns:
            negId: Negative sample ID
            negEmb: Negative sample features
            is_hard: Whether a hard negative was used
        """
        self.logger.info(f"🎯 Level 3: Keyword overlap mining for {anchorId}")
        
        # Build candidate negatives
        candidates = self._generateCandidates(anchorId, max_candidates=15)
        if not candidates:
            return self._fallbackToRandom(anchorId)
        
        # Keyword overlap scores
        keyword_scores = []
        for negId, negEmb in candidates:
            keyword_score = self._computeKeywordOverlap(anchorEmb, negEmb)
            if self.hierarchical_thresholds["level3"]["low"] <= keyword_score <= self.hierarchical_thresholds["level3"]["high"]:
                keyword_scores.append((keyword_score, negId, negEmb))
        
        if not keyword_scores:
            self.logger.info(f"⚠️ No Level 3 candidates found for {anchorId}, falling back to random")
            return self._fallbackToRandom(anchorId)
        
        # Hardest negative: highest keyword overlap score
        keyword_scores.sort(key=lambda x: x[0], reverse=True)
        best_negId, best_negEmb = keyword_scores[0][1], keyword_scores[0][2]
        best_score = keyword_scores[0][0]
        
        self.logger.info(f"🏆 Level 3 best candidate: {anchorId} -> {best_negId} (keyword_score: {best_score:.3f})")
        
        # Add to cache
        self._addToHardNegativeCache(anchorId, best_negId, best_score, best_negEmb)
        
        return best_negId, best_negEmb, True

    def _generateCandidates(self, anchorId, max_candidates=15):
        """
        Generate candidate negative samples.

        Args:
            anchorId: Anchor bug ID
            max_candidates: Maximum number of candidates

        Returns:
            candidates: List of (negId, negEmb), ...
        """
        candidates = []
        attempts = 0
        max_attempts = max_candidates * 3  # allow extra sampling attempts
        
        while len(candidates) < max_candidates and attempts < max_attempts:
            negId = self.sampleNegativeExample(anchorId)
            if negId not in [c[0] for c in candidates]:  # avoid duplicates
                try:
                    negEmb = self.preprocessor.extract(negId)
                    candidates.append((negId, negEmb))
                except Exception as e:
                    self.logger.warning(f"Failed to extract features for {negId}: {e}")
            attempts += 1
        
        return candidates

    def _fallbackToRandom(self, anchorId):
        """
        Fall back to a random negative sample.

        Args:
            anchorId: Anchor bug ID

        Returns:
            negId: Negative sample ID
            negEmb: Negative sample features
            is_hard: False
        """
        negId = self.sampleNegativeExample(anchorId)
        negEmb = self.preprocessor.extract(negId)
        self.logger.info(f"🔄 Fallback to random negative: {anchorId} -> {negId}")
        return negId, negEmb, False

    def _computeSemanticSimilarity(self, emb1, emb2):
        """
        Semantic similarity (cosine similarity on feature vectors).

        Args:
            emb1: First feature vector
            emb2: Second feature vector

        Returns:
            similarity: Semantic similarity score
        """
        return self._computeFeatureSimilarity(emb1, emb2)

    def _computeStructuralSimilarity(self, emb1, emb2):
        """
        Structural similarity (structural view of feature vectors).

        Args:
            emb1: First feature vector
            emb2: Second feature vector

        Returns:
            similarity: Structural similarity score
        """
        # Could plug in richer structural similarity here
        # For now, approximate with generic feature similarity
        return self._computeFeatureSimilarity(emb1, emb2)

    def _computeKeywordOverlap(self, emb1, emb2):
        """
        Keyword overlap score.

        Args:
            emb1: First feature vector
            emb2: Second feature vector

        Returns:
            similarity: Keyword-overlap score
        """
        # Could plug in real keyword overlap here
        # For now, approximate with feature similarity
        return self._computeFeatureSimilarity(emb1, emb2)

    def getStats(self):
        """
        Return a copy of mining statistics.

        Returns:
            stats: Statistics dict
        """
        stats = self.stats.copy()
        
        # If hierarchical mining is on, compute per-level success rates
        if hasattr(self, 'enable_hierarchical_mining') and self.enable_hierarchical_mining:
            hierarchical_stats = stats['hierarchical_stats']
            
            # Per-level success rates
            total_level1 = hierarchical_stats['level1_count']
            total_level2 = hierarchical_stats['level2_count'] 
            total_level3 = hierarchical_stats['level3_count']
            
            if total_level1 > 0:
                hierarchical_stats['level1_success_rate'] = (total_level1 / (total_level1 + 1)) * 100
            
            if total_level2 > 0:
                hierarchical_stats['level2_success_rate'] = (total_level2 / (total_level2 + 1)) * 100
                
            if total_level3 > 0:
                hierarchical_stats['level3_success_rate'] = (total_level3 / (total_level3 + 1)) * 100
        
        return stats

    def clearCache(self):
        """
        Clear the hard negative cache.
        """
        self.hard_negative_cache.clear()
        self.logger.info("Hard negative cache cleared")

    def setHardNegativeRatio(self, ratio):
        """
        Set the hard-negative sampling ratio.

        Args:
            ratio: Fraction of hard negatives (0.0-1.0)
        """
        if 0.0 <= ratio <= 1.0:
            self.hard_negative_ratio = ratio
            self.logger.info(f"Hard negative ratio set to {ratio}")
        else:
            self.logger.warning(f"Invalid ratio {ratio}, must be between 0.0 and 1.0")

    def setSimilarityThresholds(self, low, high):
        """
        Set similarity thresholds for hard-negative detection.

        Args:
            low: Lower threshold
            high: Upper threshold
        """
        if low < high:
            self.similarity_threshold_low = low
            self.similarity_threshold_high = high
            self.logger.info(f"Similarity thresholds set to [{low}, {high}]")
        else:
            self.logger.warning(f"Invalid thresholds: low={low}, high={high}")

    def setNTries(self, n):
        """
        Dynamically set n_tries.
        """
        try:
            n_int = int(n)
            if n_int > 0:
                self.nTries = n_int
                self.logger.info(f"n_tries set to {n_int}")
            else:
                self.logger.warning(f"Invalid n_tries {n}")
        except Exception:
            self.logger.warning(f"Invalid n_tries {n}")

