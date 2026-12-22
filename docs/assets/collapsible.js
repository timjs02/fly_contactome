// Collapsible sections for API reference
// Makes h2 headings toggleable to show/hide their content

document.addEventListener('DOMContentLoaded', function() {
  const headings = document.querySelectorAll('h2');
  
  headings.forEach(function(heading) {
    // Skip the main page title (h1) and any h2 that shouldn't be collapsible
    if (heading.textContent.includes('Technical API reference')) return;
    
    // Create toggle button
    const toggle = document.createElement('span');
    toggle.textContent = ' [+]';
    toggle.style.cursor = 'pointer';
    toggle.style.fontSize = '0.7em';
    toggle.style.color = '#888';
    toggle.style.marginLeft = '8px';
    toggle.style.userSelect = 'none';
    
    heading.appendChild(toggle);
    
    // Collect all content until the next h2
    const content = [];
    let sibling = heading.nextElementSibling;
    while (sibling && sibling.tagName !== 'H2') {
      content.push(sibling);
      sibling = sibling.nextElementSibling;
    }
    
    if (content.length === 0) return;
    
    // Initially collapse
    content.forEach(function(el) {
      el.style.display = 'none';
    });
    
    // Toggle on click
    toggle.addEventListener('click', function() {
      const isHidden = content[0].style.display === 'none';
      content.forEach(function(el) {
        el.style.display = isHidden ? '' : 'none';
      });
      toggle.textContent = isHidden ? ' [−]' : ' [+]';
    });
  });
});
