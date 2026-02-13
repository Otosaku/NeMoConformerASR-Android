package com.otosaku.nemoconformerasr

/**
 * NeMo Conformer ASR errors
 */
sealed class NeMoConformerASRException(message: String) : Exception(message) {
    class ModelLoadFailed(message: String) : NeMoConformerASRException("Model load failed: $message")
    class VocabularyLoadFailed(message: String) : NeMoConformerASRException("Vocabulary load failed: $message")
    class InvalidInput(message: String) : NeMoConformerASRException("Invalid input: $message")
    class InferenceFailed(message: String) : NeMoConformerASRException("Inference failed: $message")
}

/**
 * A single recognized speech segment with timing information
 */
data class ASRSegment(
    /** Start time in seconds */
    val start: Double,
    /** End time in seconds */
    val end: Double,
    /** Recognized text for this segment */
    val text: String
) {
    /** Duration in seconds */
    val duration: Double get() = end - start
}

/**
 * Result of speech recognition
 */
data class ASRResult(
    /** Full recognized text (all segments joined) */
    val text: String,
    /** Individual segments with timing */
    val segments: List<ASRSegment>,
    /** Total audio duration in seconds */
    val audioDuration: Double
)

