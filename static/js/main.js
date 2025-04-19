// Main JavaScript file for Movie Recommendation System

document.addEventListener('DOMContentLoaded', function() {
    // Initialize rating stars
    initializeRatingStars();
    
    // Initialize tooltips
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.forEach(function(tooltipTriggerEl) {
        new bootstrap.Tooltip(tooltipTriggerEl);
    });
});

// Function to handle rating stars
function initializeRatingStars() {
    const ratingContainers = document.querySelectorAll('.rating-stars');
    
    ratingContainers.forEach(container => {
        const stars = container.querySelectorAll('.star');
        const ratingInput = container.querySelector('input[name="rating"]');
        
        stars.forEach((star, index) => {
            // Show rating on hover
            star.addEventListener('mouseenter', () => {
                const currentValue = index + 0.5;
                updateStarsDisplay(stars, currentValue);
            });
            
            // Click to set rating
            star.addEventListener('click', () => {
                const ratingValue = index + 0.5;
                ratingInput.value = ratingValue;
                updateStarsDisplay(stars, ratingValue);
            });
        });
        
        // Restore original rating on mouse leave
        container.addEventListener('mouseleave', () => {
            const currentRating = parseFloat(ratingInput.value) || 0;
            updateStarsDisplay(stars, currentRating);
        });
        
        // Initialize with existing rating
        const initialRating = parseFloat(ratingInput.value) || 0;
        updateStarsDisplay(stars, initialRating);
    });
}

// Update display of rating stars
function updateStarsDisplay(stars, rating) {
    stars.forEach((star, index) => {
        const starValue = index + 0.5;
        
        if (starValue <= rating) {
            star.classList.remove('bi-star');
            star.classList.add('bi-star-fill');
        } else {
            star.classList.remove('bi-star-fill');
            star.classList.add('bi-star');
        }
    });
}

// Function to confirm actions like deleting ratings
function confirmAction(message) {
    return confirm(message);
}
