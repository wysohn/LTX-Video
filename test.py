from ltx_video.inference import infer_batched, InferenceConfigBatched


def main():
    # Define the parameters (replace with actual values)
    PROMPT = "A beautiful sunset over the ocean"
    NEGATIVE_PROMPT = "worst quality, inconsistent motion, blurry, jittery, distorted"
    IMAGE_PATH = "temp/input.png"  # Replace with actual image path
    HEIGHT = 224
    WIDTH = 384
    FRAME_RATE = 25
    NUM_FRAMES = 25
    SEED = 171198

    # Define individual configurations
    configs = [
        (PROMPT, IMAGE_PATH, 0),
        (PROMPT, IMAGE_PATH, 0),
    ]

    # Unzip to get the lists
    prompts, media_paths, start_frames = zip(*configs)

    # Create the inference configuration
    config = InferenceConfigBatched(
        prompts=list(prompts),
        negative_prompts=NEGATIVE_PROMPT,
        conditioning_media_paths_list=[list(media_paths)],
        conditioning_start_frames_list=[list(start_frames)],
        height=HEIGHT,
        width=WIDTH,
        frame_rate=FRAME_RATE,
        num_frames=NUM_FRAMES,
        seed=SEED,
        pipeline_config="configs/ltxv-2b-0.9.8-distilled.yaml",
    )

    # Run the inference
    infer_batched(config=config)


if __name__ == "__main__":
    main()
