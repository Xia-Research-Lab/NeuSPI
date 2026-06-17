import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np

def create_video_standard(gt, rec, path, fps=25):
    """Creates a comparison video for standard reconstruction (GT vs Recon)."""
    print(f"Creating video: {path}")
    writer = 'pillow'; ext = '.gif'
    if animation.writers.is_available('ffmpeg'): writer = 'ffmpeg'; ext = '.mp4'
    
    # Ensure GT is float32 [0, 1] for display
    if gt.dtype == np.uint8: gt = gt.astype(np.float32)/255.0
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
    vmin, vmax = 0.0, 1.0
    ax1.set_title("GT"); im1 = ax1.imshow(gt[0], cmap='gray', vmin=vmin, vmax=vmax)
    ax2.set_title("Reconstruction"); im2 = ax2.imshow(rec[0], cmap='gray', vmin=vmin, vmax=vmax)
    ax1.axis('off'); ax2.axis('off')
    
    def update(i):
        im1.set_data(gt[i])
        # Clip reconstruction to valid range for display
        im2.set_data(np.clip(rec[i], vmin, vmax))
        fig.suptitle(f"Frame {i}")
        
    ani = animation.FuncAnimation(fig, update, frames=len(gt), interval=100)
    try: 
        ani.save(path+ext, writer=writer, fps=fps)
        print(f"Video saved to {path+ext}")
    except Exception as e: 
        print(f"Video save failed: {e}")
    plt.close()

def create_video_decoupled(gt, rec, bg, dyn, path, fps=25):
    """Creates a comparison video for decoupled reconstruction (GT, Recon, BG, Dyn)."""
    print(f"Creating video: {path}")
    writer = 'pillow'; ext = '.gif'
    if animation.writers.is_available('ffmpeg'): writer = 'ffmpeg'; ext = '.mp4'
    
    if gt.dtype == np.uint8: gt = gt.astype(np.float32)/255.0
    
    fig, axs = plt.subplots(2, 2, figsize=(10, 10))
    axs = axs.flatten(); [ax.axis('off') for ax in axs]
    vmin, vmax = 0.0, 1.0
    
    axs[0].set_title("GT"); im0 = axs[0].imshow(gt[0], cmap='gray', vmin=vmin, vmax=vmax)
    axs[1].set_title("Final Recon"); im1 = axs[1].imshow(rec[0], cmap='gray', vmin=vmin, vmax=vmax)
    axs[2].set_title("Rigid Background"); im2 = axs[2].imshow(bg[0], cmap='gray', vmin=vmin, vmax=vmax)
    # Dynamic residual centered around 0
    axs[3].set_title("Dynamic Residual"); im3 = axs[3].imshow(dyn[0], cmap='seismic', vmin=-0.5, vmax=0.5)
    
    def update(i):
        im0.set_data(gt[i])
        im1.set_data(np.clip(rec[i], vmin, vmax))
        im2.set_data(np.clip(bg[i], vmin, vmax))
        im3.set_data(dyn[i])
        
    ani = animation.FuncAnimation(fig, update, frames=len(gt), interval=100)
    try: 
        ani.save(path+ext, writer=writer, fps=fps)
        print(f"Video saved to {path+ext}")
    except Exception as e: 
        print(f"Video save failed: {e}")
    plt.close()