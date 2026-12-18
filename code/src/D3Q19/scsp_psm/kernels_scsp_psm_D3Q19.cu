# include "kernels_scsp_psm_D3Q19.cuh"
# include <stdio.h>




// --------------------------------------------------------
// D3Q19 kernel to reset forces to zero: 
// --------------------------------------------------------

__global__ void psm_zero_forces_D3Q19(
	float* Fx,
	float* Fy,
	float* Fz,
	int nVoxels)
{
	// define current voxel:
	int i = blockIdx.x*blockDim.x + threadIdx.x;	
	if (i < nVoxels) {			
		Fx[i] = 0.0;
		Fy[i] = 0.0;
		Fz[i] = 0.0;
	}
}



// --------------------------------------------------------
// D3Q19 kernel to reset forces to zero: 
// --------------------------------------------------------

__global__ void psm_zero_particle_mapping_arrays_D3Q19(
	float* eps,
	int* pID,
	int nVoxels)
{
	// define current voxel:
	int i = blockIdx.x*blockDim.x + threadIdx.x;	
	if (i < nVoxels) {			
		eps[i] = 0.0;
		pID[i] = -1;
	}
}



// --------------------------------------------------------
// D3Q19 initialize kernel:
// --------------------------------------------------------

__global__ void scsp_psm_initial_equilibrium_D3Q19(
	float* f1,
	float* r,
	float* u,
	float* v,
	float* w,
	int nVoxels)
{
	
	// -----------------------------------------------
	// define current voxel:
	// -----------------------------------------------
	
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	
	// -----------------------------------------------
	// assign equilibrium populations:
	// -----------------------------------------------
	
	if (i < nVoxels) {			
		// useful constants: 
		const int offst = 19*i;
		equilibrium_populations_psm_D3Q19(f1,r[i],u[i],v[i],w[i],offst);
	}		
}



// --------------------------------------------------------
// D3Q19 equilibrium populations:
// --------------------------------------------------------

__device__ void equilibrium_populations_psm_D3Q19(
	float* f1,
	const float r,
	const float u,
	const float v,
	const float w,
	const int offst)
{
	// constants:
	const float w0r = r*1.0/3.0;
	const float wsr = r*1.0/18.0;
	const float wdr = r*1.0/36.0;
	const float omusq = 1.0 - 1.5*(u*u + v*v + w*w);	
	const float tux = 3.0*u;
	const float tvy = 3.0*v;
	const float twz = 3.0*w;
	// equilibrium populations:
	f1[offst+0] = w0r*(omusq);				
	float cidot3u = tux;
	f1[offst+1] = wsr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = -tux;
	f1[offst+2] = wsr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = tvy;
	f1[offst+3] = wsr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = -tvy;
	f1[offst+4] = wsr*(omusq + cidot3u*(1.0+0.5*cidot3u));	
	cidot3u = twz;
	f1[offst+5] = wsr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = -twz;
	f1[offst+6] = wsr*(omusq + cidot3u*(1.0+0.5*cidot3u));		
	cidot3u = tux+tvy;
	f1[offst+7] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = -(tux+tvy);
	f1[offst+8] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = tux+twz;
	f1[offst+9] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = -(tux+twz);
	f1[offst+10] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = tvy+twz;
	f1[offst+11] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = -(tvy+twz);
	f1[offst+12] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = tux-tvy;
	f1[offst+13] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = tvy-tux;
	f1[offst+14] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = tux-twz;
	f1[offst+15] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = twz-tux;
	f1[offst+16] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = tvy-twz;
	f1[offst+17] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
	cidot3u = twz-tvy;
	f1[offst+18] = wdr*(omusq + cidot3u*(1.0+0.5*cidot3u));
}



// --------------------------------------------------------
// D3Q19 kernel to set shear velocities at the y=0 and
// y=Ny-1 boundaries.  The shear direction is the x-dir.
// NOTE: This should be called AFTER the collide-streaming
//       step.  It should be the last calculation for the 
//       fluid update.  
// --------------------------------------------------------

__global__ void scsp_psm_set_boundary_shear_velocity_D3Q19(
	float uBot,
    float uTop,
	float* f1,													   
	float* u,
	float* v,
	float* w,
	float* r,
	int Nx,
	int Ny,
	int Nz,
	int nVoxels)
{
    // -----------------------------------------------
    // define voxel:
    // -----------------------------------------------
	
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	
	if (i < nVoxels) {		
		int zi = i/(Nx*Ny);    // z-index assuming data is ordered first x, then y, then z
		if (zi == 0) {
			int offst = 19*i;
			u[i] = uBot;
			v[i] = 0.0;
			w[i] = 0.0;
			equilibrium_populations_psm_D3Q19(f1,r[i],u[i],v[i],w[i],offst);
		} 
		if (zi == Nz-1) {
			int offst = 19*i;
			u[i] = uTop;
			v[i] = 0.0;
			w[i] = 0.0;
			equilibrium_populations_psm_D3Q19(f1,r[i],u[i],v[i],w[i],offst);
		}		
	}		
}



// --------------------------------------------------------
// D3Q19 add body force to fluid nodes:
// --------------------------------------------------------

__global__ void scsp_psm_add_body_force_D3Q19(
	float bx,
	float by,
	float bz,
	float* fx,
	float* fy,
	float* fz,
	int nVoxels)
{
	// define current voxel:
	int i = blockIdx.x*blockDim.x + threadIdx.x;	
	if (i < nVoxels) {	
		fx[i] += bx;
		fy[i] += by;
		fz[i] += bz;
	}
}



// --------------------------------------------------------
// D3Q19 kernel to map particles to the lattice, assigning
// values to eps[] and pID[] arrays.  
// --------------------------------------------------------

__global__ void scsp_psm_map_particles_to_lattice_D3Q19(
	float* eps,
	int* pID,
	sphere* spheres,
	int nSpheres,
	int Nx,
	int Ny,
	int Nz,
	int nVoxels,
	float3 Box,
	int3 pbcFlag)
{
    // -----------------------------------------------
    // define voxel:
    // -----------------------------------------------
	
	int i = blockIdx.x*blockDim.x + threadIdx.x;	
	
	if (i < nVoxels) {		
		
		// --------------------------------------------------		
		// lattice site indices:
		// --------------------------------------------------
		
        int x = i % Nx;
        int y = (i / Nx) % Ny;
        int z = i / (Nx * Ny);
		float3 r_voxel = make_float3(float(x), float(y), float(z));
		
		// --------------------------------------------------		
		// set pID[] and eps[] to default values:
		// --------------------------------------------------
		
		eps[i] = 0.0f;
		pID[i] = -1;
		const float delta = 0.5f;   // interface half-width
		
		// --------------------------------------------------		
		// loop over particles:
		// --------------------------------------------------
		
		for (int s=0; s<nSpheres; s++) {
			
			// distance between lattice site and sphere coords
            sphere p = spheres[s];
			float3 dr = r_voxel - p.r;
						
			// correct for PBC's
			dr -= roundf(dr/Box)*Box*pbcFlag;			
			float dist = length(dr);
			
			// if lattice site is inside sphere, mark it:			
			if (dist <= p.rad - delta) {
				eps[i] = 1.0f;
				pID[i] = s;
			}
			else if (dist <= p.rad + delta) {
				eps[i] = 0.5f*(1.0f - (dist - p.rad)/delta);
				pID[i] = s;
			}
		}
	}		
}



// --------------------------------------------------------
// D3Q19 kernel to map particles to the lattice, assigning
// values to eps[] and pID[] arrays.  
// Note: this method is more efficient as it is based
// on each sphere looping over the lattice sites rather
// than each lattice site looping over the spheres.
// --------------------------------------------------------

__global__ void scsp_psm_map_particles_to_lattice_2_D3Q19(
	float* eps,
	int* pID,
	const sphere* spheres,
	int nSpheres,
	int Nx,
	int Ny,
	int Nz,
	float3 Box,
	int3 pbcFlag)
{
	
    // -----------------------------------------------
    // define sphere:
    // -----------------------------------------------
	
	int s = blockIdx.x * blockDim.x + threadIdx.x;
		
	if (s < nSpheres) {
		
		// --------------------------------------------------		
		// lattice site indices:
		// --------------------------------------------------
		
		const sphere si = spheres[s];
		const float delta = 0.5f;      // interface half-width
		const float reach = si.rad + delta;
		const int halfSpan = int(ceilf(reach)) + 1;

		// --------------------------------------------------		
		// nearest voxel to sphere center:
		// --------------------------------------------------

		const int cx = int(roundf(si.r.x));
		const int cy = int(roundf(si.r.y));
		const int cz = int(roundf(si.r.z));

		// --------------------------------------------------		
		// loop over lattice footprint:
		// --------------------------------------------------

		for (int ix = -halfSpan; ix <= halfSpan; ++ix) {
			int ii = cx + ix;
			if (pbcFlag.x) {
				ii = ((ii % Nx) + Nx) % Nx;
			} else if (ii < 0 || ii >= Nx) {
				continue;
			}

			for (int iy = -halfSpan; iy <= halfSpan; ++iy) {
				int jj = cy + iy;
				if (pbcFlag.y) {
					jj = ((jj % Ny) + Ny) % Ny;
				} else if (jj < 0 || jj >= Ny) {
					continue;
				}

				for (int iz = -halfSpan; iz <= halfSpan; ++iz) {
					int kk = cz + iz;
					if (pbcFlag.z) {
						kk = ((kk % Nz) + Nz) % Nz;
					} else if (kk < 0 || kk >= Nz) {
						continue;
					}
					
					// -------------------------------------------	
					// voxel index:
					// -------------------------------------------

					int ndx = kk * Nx * Ny + jj * Nx + ii;

					// -------------------------------------------	
					// distance between voxel and sphere center:
					// -------------------------------------------

					float3 r_voxel = make_float3(float(ii), float(jj), float(kk));
					float3 dr = r_voxel - si.r;
					dr -= roundf(dr / Box) * Box * pbcFlag; // PBCs
					float dist = length(dr);
					
					// -------------------------------------------	
					// map to lattice:
					// -------------------------------------------
					
					// completely inside sphere
					if (dist <= si.rad - delta) {
						eps[ndx] = 1.0f;
						pID[ndx] = s;
					} 
					
					// at sphere interface
					else if (dist <= reach) {
						float eps_new = 0.5f * (1.0f - (dist - si.rad) / delta);
						if (eps_new > eps[ndx]) {
							eps[ndx] = eps_new;
							pID[ndx] = s;
						}
					}
					
				}
			}
		}
	}
}



// --------------------------------------------------------
// D3Q19 update kernel tailored for the partially-saturated
// method for particle suspensions, see: Noble & Torczynski,
// A Lattice-Boltzmann Method for Partially Saturated
// Computational Cells,
// International Journal of Modern Physics C, 09(08):1189–1201, 1998.
//
// This algorithm is based on the optimized "stream-collide-
// save" algorithm recommended by T. Kruger in the 
// textbook: "The Lattice Boltzmann Method: Principles
// and Practice".
// --------------------------------------------------------

__global__ void scsp_psm_stream_collide_save_D3Q19(
	float* f1,
    float* f2,
    float* r,
    float* u,
    float* v,
    float* w,
    float* eps,
    int* pID,
    int* streamIndex,
    sphere* spheres,
    float nu,
    int Nx,
    int Ny,
    int Nz,
    int nVoxels,
	float3 Box,
	int3 pbcFlag)
{
    
	// -----------------------------------------------
    // define voxel:
    // -----------------------------------------------
    
	int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < nVoxels) {
        
        // --------------------------------------------------        
        // voxel-specific parameters:
        // --------------------------------------------------
		
        const int offst = 19 * i;    
        const float epsilon = eps[i];
		const float tauinv = 2.0f/(6.0f*nu + 1.0f);   // 1/tau
        
        // --------------------------------------------------        
        // STREAMING - load populations from adjacent voxels
        // --------------------------------------------------
		
		float ft[19];
        ft[0]  = f1[streamIndex[offst+0]];                    
        ft[1]  = f1[streamIndex[offst+1]]; 
        ft[2]  = f1[streamIndex[offst+2]];  
        ft[3]  = f1[streamIndex[offst+3]];  
        ft[4]  = f1[streamIndex[offst+4]];  
        ft[5]  = f1[streamIndex[offst+5]]; 
        ft[6]  = f1[streamIndex[offst+6]];  
        ft[7]  = f1[streamIndex[offst+7]];  
        ft[8]  = f1[streamIndex[offst+8]]; 
        ft[9]  = f1[streamIndex[offst+9]]; 
        ft[10] = f1[streamIndex[offst+10]];     
        ft[11] = f1[streamIndex[offst+11]];     
        ft[12] = f1[streamIndex[offst+12]];     
        ft[13] = f1[streamIndex[offst+13]];     
        ft[14] = f1[streamIndex[offst+14]];     
        ft[15] = f1[streamIndex[offst+15]];     
        ft[16] = f1[streamIndex[offst+16]];     
        ft[17] = f1[streamIndex[offst+17]];     
        ft[18] = f1[streamIndex[offst+18]];     
                
        // --------------------------------------------------
        // MACROS - calculate the velocity and density
        // --------------------------------------------------
		
        float rho = ft[0]+ft[1]+ft[2]+ft[3]+ft[4]+ft[5]+ft[6]+ft[7]+ft[8]+ft[9]+ft[10]+ft[11]+
                    ft[12]+ft[13]+ft[14]+ft[15]+ft[16]+ft[17]+ft[18];
        float rhoinv = 1.0f / rho;
        float ux = rhoinv*(ft[1] + ft[7] + ft[9]  + ft[13] + ft[15] - (ft[2] + ft[8]  + ft[10] + ft[14] + ft[16]));
        float vy = rhoinv*(ft[3] + ft[7] + ft[11] + ft[14] + ft[17] - (ft[4] + ft[8]  + ft[12] + ft[13] + ft[18]));
        float wz = rhoinv*(ft[5] + ft[9] + ft[11] + ft[16] + ft[18] - (ft[6] + ft[10] + ft[12] + ft[15] + ft[17]));
        
        // --------------------------------------------------
        // COLLISION - Standard equilibrium populations
        // --------------------------------------------------
		
		float feq[19];
		equilibrium_populations_psm_D3Q19(feq,rho,ux,vy,wz);
		
        // --------------------------------------------------
        // PSM MODIFICATION (Noble & Torczynski, 1998)
		// for fully or partially solid cells:
        // --------------------------------------------------
		
        if (epsilon > 0.0f) {
			
			// Calculate weighting factor B(eps, tau) where (tau - 0.5) = 3*nu
            float tau_minus_half = 3.0f * nu;
            float B = (epsilon * tau_minus_half) / ((1.0f - epsilon) + tau_minus_half);
						
            // Unravel 1D index into 3D grid spatial coordinates (x, y, z)
            int x = i % Nx;
            int y = (i / Nx) % Ny;
            int z = i / (Nx * Ny);

            // Distance between lattice site and particle center
            int id = pID[i];
            sphere p = spheres[id];
            float rx = (float)x - p.r.x;
            float ry = (float)y - p.r.y;
            float rz = (float)z - p.r.z;   
						
			// Correct for PBCs
			rx -= roundf(rx/Box.x)*Box.x*pbcFlag.x;
			ry -= roundf(ry/Box.y)*Box.y*pbcFlag.y;
			rz -= roundf(rz/Box.z)*Box.z*pbcFlag.z;
						
			// Compute local solid velocity: u_s = V_p + omega_p x (x - X_p)
            float usx = p.v.x + (p.w.y * rz - p.w.z * ry);
            float usy = p.v.y + (p.w.z * rx - p.w.x * rz);
            float usz = p.v.z + (p.w.x * ry - p.w.y * rx);
						
			// Equilibrium populations based on solid velocity
			float feqS[19];
			equilibrium_populations_psm_D3Q19(feqS,rho,usx,usy,usz);
			
            // Direction opposite lookup map for D3Q19
            const int opp[19] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
			
			// hydrodynamic forces acting on the particles
            float fx_node = 0.0f;
            float fy_node = 0.0f;
            float fz_node = 0.0f;
			
			// Define D3Q19 lattice velocity vectors
            const float cx[19] = {0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f,  0.0f,  0.0f};
            const float cy[19] = {0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f, -1.0f,  1.0f,  0.0f,  0.0f,  1.0f, -1.0f};
            const float cz[19] = {0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f,  0.0f,  0.0f, -1.0f,  1.0f, -1.0f,  1.0f};
						
            // Blended collision operator
            for (int q=0; q<19; q++) {
				// fluid portion
				int qopp = opp[q];
                float omegaF = -(ft[q] - feq[q])*tauinv;
				float omegaS = ft[qopp] - ft[q] + feqS[q] - feq[qopp];  // non-equil BB solid collision
				f2[offst + q] = ft[q] + (1.0f - B)*omegaF + B*omegaS;
				// sum hydrodynamic forces acting on the particle due to momemtum exchange
                fx_node += omegaS*cx[q];
                fy_node += omegaS*cy[q];
                fz_node += omegaS*cz[q];
            }
            fx_node *= B;
			fy_node *= B;
			fz_node *= B;
			
			// negative of the momentum-exchange force is applied to the particle
            fx_node *= -1.0f;
			fy_node *= -1.0f;
			fz_node *= -1.0f;
						
			// Add local hydrodynamic forces to the particle            
			atomicAdd(&spheres[id].f.x, fx_node);
            atomicAdd(&spheres[id].f.y, fy_node);
            atomicAdd(&spheres[id].f.z, fz_node);

            // Add local hydrodynamic torques to the particle, T = r x F
			atomicAdd(&spheres[id].t.x, ry * fz_node - rz * fy_node);
            atomicAdd(&spheres[id].t.y, rz * fx_node - rx * fz_node);
            atomicAdd(&spheres[id].t.z, rx * fy_node - ry * fx_node);			
			
        } 
		
        // --------------------------------------------------
        // Standard fluid collision:
        // --------------------------------------------------
		
		else {
            for (int q=0; q<19; q++) {
				f2[offst + q] = ft[q] - tauinv*(ft[q] - feq[q]);
			}
        }

        // --------------------------------------------------        
        // SAVE - write macros to arrays 
        // --------------------------------------------------
		
        r[i] = rho;
        u[i] = ux;
        v[i] = vy;
        w[i] = wz;
    }
}



// --------------------------------------------------------
// D3Q19 update kernel tailored for the partially-saturated
// method for particle suspensions, see: Noble & Torczynski,
// A Lattice-Boltzmann Method for Partially Saturated
// Computational Cells,
// International Journal of Modern Physics C, 09(08):1189–1201, 1998.
//
// This algorithm is based on the optimized "stream-collide-
// save" algorithm recommended by T. Kruger in the 
// textbook: "The Lattice Boltzmann Method: Principles
// and Practice".
//
// This kernel also includes external forces via the Guo forcing
// term in the computation.
// --------------------------------------------------------

__global__ void scsp_psm_stream_collide_save_forcing_D3Q19(
	float* f1,
    float* f2,
    float* r,
    float* u,
    float* v,
    float* w,
	float* Fx,
	float* Fy,
	float* Fz,
    float* eps,
    int* pID,
    int* streamIndex,
    sphere* spheres,
    float nu,
    int Nx,
    int Ny,
    int Nz,
    int nVoxels,
	float3 Box,
	int3 pbcFlag)
{
    
	// -----------------------------------------------
    // define voxel:
    // -----------------------------------------------
    
	int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    if (i < nVoxels) {
        
        // --------------------------------------------------        
        // voxel-specific parameters:
        // --------------------------------------------------
		
        const int offst = 19 * i;    
        const float epsilon = eps[i];
		const float tauinv = 2.0f/(6.0f*nu + 1.0f);   // 1/tau
        
        // --------------------------------------------------        
        // STREAMING - load populations from adjacent voxels
        // --------------------------------------------------
		
		float ft[19];
        ft[0]  = f1[streamIndex[offst+0]];                    
        ft[1]  = f1[streamIndex[offst+1]]; 
        ft[2]  = f1[streamIndex[offst+2]];  
        ft[3]  = f1[streamIndex[offst+3]];  
        ft[4]  = f1[streamIndex[offst+4]];  
        ft[5]  = f1[streamIndex[offst+5]]; 
        ft[6]  = f1[streamIndex[offst+6]];  
        ft[7]  = f1[streamIndex[offst+7]];  
        ft[8]  = f1[streamIndex[offst+8]]; 
        ft[9]  = f1[streamIndex[offst+9]]; 
        ft[10] = f1[streamIndex[offst+10]];     
        ft[11] = f1[streamIndex[offst+11]];     
        ft[12] = f1[streamIndex[offst+12]];     
        ft[13] = f1[streamIndex[offst+13]];     
        ft[14] = f1[streamIndex[offst+14]];     
        ft[15] = f1[streamIndex[offst+15]];     
        ft[16] = f1[streamIndex[offst+16]];     
        ft[17] = f1[streamIndex[offst+17]];     
        ft[18] = f1[streamIndex[offst+18]];     
                
        // --------------------------------------------------
        // MACROS - calculate the velocity and density
        // --------------------------------------------------
		
        float rho = ft[0]+ft[1]+ft[2]+ft[3]+ft[4]+ft[5]+ft[6]+ft[7]+ft[8]+ft[9]+ft[10]+ft[11]+
                    ft[12]+ft[13]+ft[14]+ft[15]+ft[16]+ft[17]+ft[18];
        float rhoinv = 1.0f / rho;
        float ux = rhoinv*(ft[1] + ft[7] + ft[9]  + ft[13] + ft[15] - (ft[2] + ft[8]  + ft[10] + ft[14] + ft[16]) + 0.5*Fx[i]);
        float vy = rhoinv*(ft[3] + ft[7] + ft[11] + ft[14] + ft[17] - (ft[4] + ft[8]  + ft[12] + ft[13] + ft[18]) + 0.5*Fy[i]);
        float wz = rhoinv*(ft[5] + ft[9] + ft[11] + ft[16] + ft[18] - (ft[6] + ft[10] + ft[12] + ft[15] + ft[17]) + 0.5*Fz[i]);
        
        // --------------------------------------------------
        // COLLISION - Standard equilibrium populations
        // --------------------------------------------------
		
		float feq[19];
		equilibrium_populations_psm_D3Q19(feq,rho,ux,vy,wz);
		
        // --------------------------------------------------
        // GUO FORCING - incorporate external forces
        // --------------------------------------------------
		
		float F[19];
		guo_forcing_psm_D3Q19(F,Fx[i],Fy[i],Fz[i],ux,vy,wz,tauinv);
		
        // --------------------------------------------------
        // PSM MODIFICATION (Noble & Torczynski, 1998)
		// for fully or partially solid cells:
        // --------------------------------------------------
		
        if (epsilon > 0.0f) {
			
			// Calculate weighting factor B(eps, tau) where (tau - 0.5) = 3*nu
            float tau_minus_half = 3.0f * nu;
            float B = (epsilon * tau_minus_half) / ((1.0f - epsilon) + tau_minus_half);
						
            // Unravel 1D index into 3D grid spatial coordinates (x, y, z)
            int x = i % Nx;
            int y = (i / Nx) % Ny;
            int z = i / (Nx * Ny);

            // Distance between lattice site and particle center
            int id = pID[i];
            sphere p = spheres[id];
            float rx = (float)x - p.r.x;
            float ry = (float)y - p.r.y;
            float rz = (float)z - p.r.z;   
						
			// Correct for PBCs
			rx -= roundf(rx/Box.x)*Box.x*pbcFlag.x;
			ry -= roundf(ry/Box.y)*Box.y*pbcFlag.y;
			rz -= roundf(rz/Box.z)*Box.z*pbcFlag.z;
						
			// Compute local solid velocity: u_s = V_p + omega_p x (x - X_p)
            float usx = p.v.x + (p.w.y * rz - p.w.z * ry);
            float usy = p.v.y + (p.w.z * rx - p.w.x * rz);
            float usz = p.v.z + (p.w.x * ry - p.w.y * rx);
						
			// Equilibrium populations based on solid velocity
			float feqS[19];
			equilibrium_populations_psm_D3Q19(feqS,rho,usx,usy,usz);
			
            // Direction opposite lookup map for D3Q19
            const int opp[19] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
			
			// hydrodynamic forces acting on the particles
            float fx_node = 0.0f;
            float fy_node = 0.0f;
            float fz_node = 0.0f;
			
			// Define D3Q19 lattice velocity vectors
            const float cx[19] = {0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f,  0.0f,  0.0f};
            const float cy[19] = {0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f, -1.0f,  1.0f,  0.0f,  0.0f,  1.0f, -1.0f};
            const float cz[19] = {0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f,  0.0f,  0.0f, -1.0f,  1.0f, -1.0f,  1.0f};
						
            // Blended collision operator
            for (int q=0; q<19; q++) {
				// fluid portion				
                float omegaF = -(ft[q] - feq[q])*tauinv;
				// non-equil BB solid collision
				int qopp = opp[q];
				float omegaS = ft[qopp] - ft[q] + feqS[q] - feq[qopp];
				f2[offst + q] = ft[q] + (1.0f - B)*omegaF + B*omegaS + (1.0f - B)*F[q];
				// sum hydrodynamic forces acting on the particle due to momemtum exchange
                fx_node += omegaS*cx[q];
                fy_node += omegaS*cy[q];
                fz_node += omegaS*cz[q];
            }
            fx_node *= B;
			fy_node *= B;
			fz_node *= B;
			
			// negative of the momentum-exchange force is applied to the particle
            fx_node *= -1.0f;
			fy_node *= -1.0f;
			fz_node *= -1.0f;
						
			// Add local hydrodynamic forces to the particle            
			atomicAdd(&spheres[id].f.x, fx_node);
            atomicAdd(&spheres[id].f.y, fy_node);
            atomicAdd(&spheres[id].f.z, fz_node);

            // Add local hydrodynamic torques to the particle, T = r x F
			atomicAdd(&spheres[id].t.x, ry * fz_node - rz * fy_node);
            atomicAdd(&spheres[id].t.y, rz * fx_node - rx * fz_node);
            atomicAdd(&spheres[id].t.z, rx * fy_node - ry * fx_node);
						
        } 
		
        // --------------------------------------------------
        // Standard fluid collision:
        // --------------------------------------------------
		
		else {
            for (int q=0; q<19; q++) {
				f2[offst + q] = ft[q] - tauinv*(ft[q] - feq[q]) + F[q];
			}
        }

        // --------------------------------------------------        
        // SAVE - write macros to arrays 
        // --------------------------------------------------
		
        r[i] = rho;
        u[i] = ux;
        v[i] = vy;
        w[i] = wz;
    }
}



// --------------------------------------------------------
// D3Q19 equilibrium populations:
// NOTE: the f[19] array here is a local array
// --------------------------------------------------------

__device__ void equilibrium_populations_psm_D3Q19(
	float* f,
	const float r,
	const float u,
	const float v,
	const float w)
{
	// constants:
	const float w0r = r*1.0f/3.0f;
	const float wsr = r*1.0f/18.0f;
	const float wdr = r*1.0f/36.0f;
	const float omusq = 1.0f - 1.5f*(u*u + v*v + w*w);	
	const float tux = 3.0f*u;
	const float tvy = 3.0f*v;
	const float twz = 3.0f*w;
	// equilibrium populations:
	f[0] = w0r*(omusq);				
	float cidot3u = tux;
	f[1] = wsr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = -tux;
	f[2] = wsr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = tvy;
	f[3] = wsr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = -tvy;
	f[4] = wsr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));	
	cidot3u = twz;
	f[5] = wsr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = -twz;
	f[6] = wsr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));		
	cidot3u = tux+tvy;
	f[7] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = -(tux+tvy);
	f[8] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = tux+twz;
	f[9] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = -(tux+twz);
	f[10] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = tvy+twz;
	f[11] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = -(tvy+twz);
	f[12] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = tux-tvy;
	f[13] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = tvy-tux;
	f[14] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = tux-twz;
	f[15] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = twz-tux;
	f[16] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = tvy-twz;
	f[17] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
	cidot3u = twz-tvy;
	f[18] = wdr*(omusq + cidot3u*(1.0f+0.5f*cidot3u));
}



// --------------------------------------------------------
// Guo forcing term for the D3Q19 lattice:
// --------------------------------------------------------

__device__ void guo_forcing_psm_D3Q19(
	float* F,	
	const float Fx,
	const float Fy,
	const float Fz,
	const float ux,
	const float vy,
	const float wz,
	const float tauinv)
{
	// constants:
	const float w0 = 1.0f/3.0f;
	const float ws = 1.0f/18.0f;
	const float wd = 1.0f/36.0f;
	const float omomega2 = 1.0f - 0.5f*tauinv;
	
	// ---------------------------------------------
	// Guo forcing terms (assuming dt = 1):
	// ---------------------------------------------
	
	// direction 0:
	float evel = 0.0f;       // e dot velocity
	float emiu = 0.0f-ux;    // e minus u
	float emiv = 0.0f-vy;    // e minus v
	float emiw = 0.0f-wz;    // e minus w
	float frc = w0*(Fx*(3.0f*emiu) + Fy*(3.0f*emiv) + Fz*(3.0f*emiw));
	F[0] = omomega2*frc;
	
	// direction 1:
	evel = ux;
	emiu = 1.0f-ux;
	emiv = 0.0f-vy;
	emiw = 0.0f-wz;
	frc = ws*(Fx*(3.0f*emiu + 9.0f*evel) + Fy*(3.0f*emiv) + Fz*(3.0f*emiw));
	F[1] = omomega2*frc;
	
	// direction 2
	evel = -ux;
	emiu = -1.0f-ux;
	emiv = 0.0f-vy;
	emiw = 0.0f-wz;
	frc = ws*(Fx*(3.0f*emiu - 9.0f*evel) + Fy*(3.0f*emiv) + Fz*(3.0f*emiw));
	F[2] = omomega2*frc;
	
	// direction 3
	evel = vy;
	emiu = 0.0f-ux;
	emiv = 1.0f-vy;
	emiw = 0.0f-wz;
	frc = ws*(Fx*(3.0f*emiu) + Fy*(3.0f*emiv + 9.0f*evel) + Fz*(3.0f*emiw));
	F[3] = omomega2*frc;
	
	// direction 4
	evel = -vy;
	emiu = 0.0f-ux;
	emiv = -1.0f-vy;
	emiw = 0.0f-wz;
	frc = ws*(Fx*(3.0f*emiu) + Fy*(3.0f*emiv - 9.0f*evel) + Fz*(3.0f*emiw));
	F[4] = omomega2*frc;
	
	// direction 5
	evel = wz;
	emiu = 0.0f-ux;
	emiv = 0.0f-vy;
	emiw = 1.0f-wz;
	frc = ws*(Fx*(3.0f*emiu) + Fy*(3.0f*emiv) + Fz*(3.0f*emiw + 9.0f*evel));
	F[5] = omomega2*frc;
	
	// direction 6
	evel = -wz;
	emiu = 0.0f-ux;
	emiv = 0.0f-vy;
	emiw = -1.0f-wz;
	frc = ws*(Fx*(3.0f*emiu) + Fy*(3.0f*emiv) + Fz*(3.0f*emiw - 9.0f*evel));
	F[6] = omomega2*frc;
	
	// direction 7
	evel = ux+vy;
	emiu = 1.0f-ux;
	emiv = 1.0f-vy;
	emiw = 0.0f-wz;
	frc = wd*(Fx*(3.0f*emiu + 9.0f*evel) + Fy*(3.0f*emiv + 9.0f*evel) + Fz*(3.0f*emiw));
	F[7] = omomega2*frc;
	
	// direction 8
	evel = -ux-vy;
	emiu = -1.0f-ux;
	emiv = -1.0f-vy;
	emiw = 0.0f-wz;
	frc = wd*(Fx*(3.0f*emiu - 9.0f*evel) + Fy*(3.0f*emiv - 9.0f*evel) + Fz*(3.0f*emiw));
	F[8] = omomega2*frc;
	
	// direction 9
	evel = ux+wz;
	emiu = 1.0f-ux;
	emiv = 0.0f-vy;
	emiw = 1.0f-wz;
	frc = wd*(Fx*(3.0f*emiu + 9.0f*evel) + Fy*(3.0f*emiv) + Fz*(3.0f*emiw + 9.0f*evel));
	F[9] = omomega2*frc;
	
	// direction 10
	evel = -ux-wz;
	emiu = -1.0f-ux;
	emiv = 0.0f-vy;
	emiw = -1.0f-wz;
	frc = wd*(Fx*(3.0f*emiu - 9.0f*evel) + Fy*(3.0f*emiv) + Fz*(3.0f*emiw - 9.0f*evel));
	F[10] = omomega2*frc;
	
	// direction 11
	evel = vy+wz;
	emiu = 0.0f-ux;
	emiv = 1.0f-vy;
	emiw = 1.0f-wz;
	frc = wd*(Fx*(3.0f*emiu) + Fy*(3.0f*emiv + 9.0f*evel) + Fz*(3.0f*emiw + 9.0f*evel));
	F[11] = omomega2*frc;
	
	// direction 12
	evel = -vy-wz;
	emiu = 0.0f-ux;
	emiv = -1.0f-vy;
	emiw = -1.0f-wz;
	frc = wd*(Fx*(3.0f*emiu) + Fy*(3.0f*emiv - 9.0f*evel) + Fz*(3.0f*emiw - 9.0f*evel));
	F[12] = omomega2*frc;
	
	// direction 13
	evel = ux-vy;
	emiu = 1.0f-ux;
	emiv = -1.0f-vy;
	emiw = 0.0f-wz;
	frc = wd*(Fx*(3.0f*emiu + 9.0f*evel) + Fy*(3.0f*emiv - 9.0f*evel) + Fz*(3.0f*emiw));
	F[13] = omomega2*frc;
	
	// direction 14
	evel = -ux+vy;
	emiu = -1.0f-ux;
	emiv = 1.0f-vy;
	emiw = 0.0f-wz;
	frc = wd*(Fx*(3.0f*emiu - 9.0f*evel) + Fy*(3.0f*emiv + 9.0f*evel) + Fz*(3.0f*emiw));
	F[14] = omomega2*frc;
	
	// direction 15
	evel = ux-wz;
	emiu = 1.0f-ux;
	emiv = 0.0f-vy;
	emiw = -1.0f-wz; 
	frc = wd*(Fx*(3.0f*emiu + 9.0f*evel) + Fy*(3.0f*emiv) + Fz*(3.0f*emiw - 9.0f*evel));
	F[15] = omomega2*frc;
	
	// direction 16
	evel = -ux+wz;
	emiu = -1.0f-ux;
	emiv = 0.0f-vy;
	emiw = 1.0f-wz;
	frc = wd*(Fx*(3.0f*emiu - 9.0f*evel) + Fy*(3.0f*emiv) + Fz*(3.0f*emiw + 9.0f*evel));
	F[16] = omomega2*frc;
	
	// direction 17
	evel = vy-wz;
	emiu = 0.0f-ux;
	emiv = 1.0f-vy;
	emiw = -1.0f-wz;
	frc = wd*(Fx*(3.0f*emiu) + Fy*(3.0f*emiv + 9.0f*evel) + Fz*(3.0f*emiw - 9.0f*evel));
	F[17] = omomega2*frc;
	
	// direction 18
	evel = -vy+wz;
	emiu = 0.0f-ux;
	emiv = -1.0f-vy;
	emiw = 1.0f-wz;
	frc = wd*(Fx*(3.0f*emiu) + Fy*(3.0f*emiv - 9.0f*evel) + Fz*(3.0f*emiw + 9.0f*evel));
	F[18] = omomega2*frc;
}











// ******************************************************************************
//	Shan-Chen single-component, multi-phase model...
// ******************************************************************************












// --------------------------------------------------------
// D3Q19 kernel to calculate Shan-Chen forces for a single-
// component, multi-phase psuedopotential model
// --------------------------------------------------------

__global__ void scmp_psm_Shan_Chen_Forces_D3Q19(
	float* f1,
	float* r,
	float* Fx,
	float* Fy,
	float* Fz,
	int* nList,
	int nVoxels,
	float G)
{
    // -----------------------------------------------
    // define voxel:
    // -----------------------------------------------
	
	int i = blockIdx.x*blockDim.x + threadIdx.x;	
	
	if (i < nVoxels) {		
		
		// local voxel info:
		const int offst = i*19;
		const float ws = 1.0f/18.0f;
		const float wd = 1.0f/36.0f;
		float p0 = psi_Carn_Starl_SCMP(r[i]);
		
		// neighbor psi values:
		float p1 = psi_Carn_Starl_SCMP(r[nList[offst+1]]);
		float p2 = psi_Carn_Starl_SCMP(r[nList[offst+2]]);
		float p3 = psi_Carn_Starl_SCMP(r[nList[offst+3]]);
		float p4 = psi_Carn_Starl_SCMP(r[nList[offst+4]]);
		float p5 = psi_Carn_Starl_SCMP(r[nList[offst+5]]);
		float p6 = psi_Carn_Starl_SCMP(r[nList[offst+6]]);
		float p7 = psi_Carn_Starl_SCMP(r[nList[offst+7]]);
		float p8 = psi_Carn_Starl_SCMP(r[nList[offst+8]]);
		float p9 = psi_Carn_Starl_SCMP(r[nList[offst+9]]);
		float p10 = psi_Carn_Starl_SCMP(r[nList[offst+10]]);
		float p11 = psi_Carn_Starl_SCMP(r[nList[offst+11]]);
		float p12 = psi_Carn_Starl_SCMP(r[nList[offst+12]]);
		float p13 = psi_Carn_Starl_SCMP(r[nList[offst+13]]);
		float p14 = psi_Carn_Starl_SCMP(r[nList[offst+14]]);
		float p15 = psi_Carn_Starl_SCMP(r[nList[offst+15]]);
		float p16 = psi_Carn_Starl_SCMP(r[nList[offst+16]]);
		float p17 = psi_Carn_Starl_SCMP(r[nList[offst+17]]);
		float p18 = psi_Carn_Starl_SCMP(r[nList[offst+18]]);							
		
		// sum neighbor psi values times wi times ei				
		float sumNbrPsix = ws*p1 + wd*p7 + wd*p9  + wd*p13 + wd*p15 - (ws*p2 + wd*p8  + wd*p10 + wd*p14 + wd*p16);
		float sumNbrPsiy = ws*p3 + wd*p7 + wd*p11 + wd*p14 + wd*p17 - (ws*p4 + wd*p8  + wd*p12 + wd*p13 + wd*p18);
		float sumNbrPsiz = ws*p5 + wd*p9 + wd*p11 + wd*p16 + wd*p18 - (ws*p6 + wd*p10 + wd*p12 + wd*p15 + wd*p17);
		
		// Shan-Chen forces
		Fx[i] += -p0*G*(sumNbrPsix);			
		Fy[i] += -p0*G*(sumNbrPsiy);
		Fz[i] += -p0*G*(sumNbrPsiz);
        
	}		
}



// --------------------------------------------------------
// standard psuedo-potential for Shan-Chen model:
// --------------------------------------------------------

__device__ float psi_SC_SCMP(float rho)
{
	// potential 1:
	float rho0 = 0.8f;
	return rho0*(1.0f - expf(-rho/rho0));
}



// --------------------------------------------------------
// Carnahan_Starling equation of state psuedopotential
// --------------------------------------------------------

__device__ float psi_Carn_Starl_SCMP(float rho)
{
    // parameters:
    const float a = 0.60f;
    const float b = 1.19f;
    const float T = 0.845f * (0.3773f * a / b);  // Temp (T/Tc = 0.76)
    const float G = -1.0f;

    // pressure EOS:
    float br4 = 0.25f * b * rho;
    float ombr4 = 1.0f - br4;
    float pres = rho * T * (1.0f + br4 + br4*br4 - br4*br4*br4)/(ombr4*ombr4*ombr4) - a*rho*rho;

    // pseudopotential:
    const float cs2 = 1.0f / 3.0f;
    float arg = 2.0f * (pres - cs2 * rho) / (cs2 * G);
    return sqrtf(fmaxf(arg, 0.0f)); // fmaxf prevents NaN on transient overshoots
}



// --------------------------------------------------------
// D3Q19 kernel to calculate Shan-Chen fluid-fluid and 
// fluid-solid (particle wetting) forces altogether 
// for a single-component, multi-phase psuedopotential model
// --------------------------------------------------------

__global__ void scmp_psm_Shan_Chen_Combined_Forces_D3Q19(
	float* f1,
	float* r,
	float* Fx,
	float* Fy,
	float* Fz,
    float* eps,
    int* pID,
	int* nList,
	sphere* spheres,
	int Nx,
	int Ny,
	int Nz,
	int nVoxels,
	float rhoSphere,
	float G,
	float3 Box,
	int3 pbcFlag)
{
    // -----------------------------------------------
    // define voxel:
    // -----------------------------------------------
	
	int i = blockIdx.x*blockDim.x + threadIdx.x;	
	
	if (i < nVoxels) {		
		
		// return if inside a solid particle:
		const float eps0 = eps[i];
		if (eps0 >= 1.0f) return; // Skip interior solid nodes
		
		// precompute solid potential once per thread
		const float psiSphere = psi_Carn_Starl_SCMP(rhoSphere);
				
		// local voxel info:
		const int offst = i*19;
		const float ws = 1.0f/18.0f;
		const float wd = 1.0f/36.0f;
		const float p0 = (1.0f - eps0) * psi_Carn_Starl_SCMP(r[i]);
		
		// lattice information
		const float w[19] = {0.0f, ws, ws, ws, ws, ws, ws, wd, wd, wd, wd, wd, wd, wd, wd, wd, wd, wd, wd};				
		const float cx[19] = {0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f,  0.0f,  0.0f};
		const float cy[19] = {0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f, -1.0f,  1.0f,  0.0f,  0.0f,  1.0f, -1.0f};
		const float cz[19] = {0.0f,  0.0f,  0.0f,  0.0f,  0.0f,  1.0f, -1.0f,  0.0f,  0.0f,  1.0f, -1.0f,  1.0f, -1.0f,  0.0f,  0.0f, -1.0f,  1.0f, -1.0f,  1.0f};
		
		// values for sum of neighboring potential values:
		float sumNbrPsix = 0.0f;
		float sumNbrPsiy = 0.0f;
		float sumNbrPsiz = 0.0f;
		
		// loop over neighbors:
		for (int q = 1; q < 19; q++) {
				
			// neighbor node ID and eps value
			int nb = nList[offst+q];
			float eps_nb = eps[nb];
			
			// neighbor potential (weighted combination of fluid and solid)
			float psi_fluid_nb = (1.0f - eps_nb) * psi_Carn_Starl_SCMP(r[nb]);
			float psi_solid_nb = eps_nb * psiSphere;
			float p_nb = psi_fluid_nb + psi_solid_nb;
			
			// sum values
			sumNbrPsix += w[q] * p_nb * cx[q];
			sumNbrPsiy += w[q] * p_nb * cy[q];
			sumNbrPsiz += w[q] * p_nb * cz[q];
			
			// apply equal-and-opposite capillary force & torque to mobile sphere
			if (eps_nb > 0.0f) {
				
				// neighboring sphere ID:
				int sid = pID[nb];
				
				// calculate force and torque:
				if (sid >= 0) {
					
					// force on fluid from solid neighbor:
					float fwx = -p0 * G * w[q] * psi_solid_nb * cx[q];
					float fwy = -p0 * G * w[q] * psi_solid_nb * cy[q];
					float fwz = -p0 * G * w[q] * psi_solid_nb * cz[q];

					// equal-and-opposite reaction force on sphere:
					float fsx = -fwx;
					float fsy = -fwy;
					float fsz = -fwz;

					// neighbor node position relative to sphere center (for torque)
					int nx = nb % Nx;
					int ny = (nb / Nx) % Ny;
					int nz = nb / (Nx * Ny);		           
					
					sphere sp = spheres[sid];
					float rx = (float)nx - sp.r.x;
					float ry = (float)ny - sp.r.y;
					float rz = (float)nz - sp.r.z;

					rx -= roundf(rx / Box.x) * Box.x * pbcFlag.x;
					ry -= roundf(ry / Box.y) * Box.y * pbcFlag.y;
					rz -= roundf(rz / Box.z) * Box.z * pbcFlag.z;
					
					// add up force					
					atomicAdd(&spheres[sid].f.x, fsx);
					atomicAdd(&spheres[sid].f.y, fsy);
					atomicAdd(&spheres[sid].f.z, fsz);
					
					// add up torque
					atomicAdd(&spheres[sid].t.x, ry * fsz - rz * fsy);
					atomicAdd(&spheres[sid].t.y, rz * fsx - rx * fsz);
					atomicAdd(&spheres[sid].t.z, rx * fsy - ry * fsx);
				}
				
			}
			
		}
			
		// apply fluid forces to fluid force arrays:
		Fx[i] += -p0 * G * sumNbrPsix;
		Fy[i] += -p0 * G * sumNbrPsiy;
		Fz[i] += -p0 * G * sumNbrPsiz;	
		        
	}	
		
}















// ******************************************************************************
//	Rigid sphere dynamics...
// ******************************************************************************















// --------------------------------------------------------
// kernel to zero sphere forces & torques:
// --------------------------------------------------------

__global__ void zero_sphere_forces_torques_D3Q19(
	sphere* spheres,	
	int nSpheres)
{
	// define sphere:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nSpheres) {
		spheres[i].f = make_float3(0.0f,0.0f,0.0f);
		spheres[i].t = make_float3(0.0f,0.0f,0.0f);
	}
}



// --------------------------------------------------------
// kernel to zero sphere forces & torques & velocities:
// --------------------------------------------------------

__global__ void zero_sphere_forces_torques_velocities_D3Q19(
	sphere* spheres,	
	int nSpheres)
{
	// define sphere:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nSpheres) {
		spheres[i].f = make_float3(0.0f,0.0f,0.0f);
		spheres[i].t = make_float3(0.0f,0.0f,0.0f);
		spheres[i].v = make_float3(0.0f,0.0f,0.0f);
		spheres[i].w = make_float3(0.0f,0.0f,0.0f);
	}
}



// --------------------------------------------------------
// kernel to update sphere position and orientation, first
// half-step for the velocity-verlet algorithm:
//
// Note: maybe consider storing the particle half-step
// positions to use in the mapping to lattice.  This may
// improve accuracy
//
// --------------------------------------------------------

__global__ void update_sphere_position_orientation_verlet_1_D3Q19(
	sphere* spheres,
	float dt,
	float3 Box,
	int3 pbcFlag,
	int nSpheres)
{
	// define sphere:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nSpheres) {
		float3 accel = spheres[i].f/spheres[i].mass;
		float3 angac = spheres[i].t/spheres[i].I;		
		spheres[i].r += spheres[i].v*dt + 0.5f*dt*dt*accel;
		spheres[i].r -= floorf(spheres[i].r/Box)*Box*pbcFlag;  // PBC's
		spheres[i].v += 0.5f*dt*accel;
		spheres[i].w += 0.5f*dt*angac;
	}
}



// --------------------------------------------------------
// kernel to update sphere position and orientation, second
// half-step for the velocity-verlet algorithm:
// --------------------------------------------------------

__global__ void update_sphere_position_orientation_verlet_2_D3Q19(
	sphere* spheres,
	float dt,
	int nSpheres)
{
	// define sphere:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nSpheres) {
		float3 accel = spheres[i].f/spheres[i].mass;
		float3 angac = spheres[i].t/spheres[i].I;
		spheres[i].v += 0.5*dt*accel;
		spheres[i].w += 0.5*dt*angac;
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate sphere-wall interactions:
// --------------------------------------------------------

__global__ void sphere_wall_forces_zdir_PSM(
	sphere* spheres,
	contact dem,
	float dt,
	int nSpheres,
	float3 Box)
{
	// define sphere:
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	if (i < nSpheres) {

		// sphere parameters:
		const float zi = spheres[i].r.z;
		const float Ri = spheres[i].rad;

		// parameters from DEM struct:
		const float kN = dem.kN;
		const float kT = dem.kT;
		const float cN = dem.cN;
		const float cT = dem.cT;
		const float muFric = dem.muFric;

		// wall parameters:
		const float zBot = 1.0f;
		const float zTop = Box.z - 1.0f;
		bool inContact = false;

		// -------------------------------------
		// bottom wall (at z = 1.0):
		// -------------------------------------

		if ((zi - Ri) < zBot) {
			
			inContact = true;

			// unit normal pointing from bottom wall into domain (+z)
			const float3 uij = make_float3(0.0f, 0.0f, 1.0f);

			// geometry & contact point velocity (stationary wall => v_wall = 0)
			const float overlap = zBot - (zi - Ri);
			const float3 rc_i = -Ri * uij;
			const float3 vij = spheres[i].v + cross(spheres[i].w, rc_i);
			const float uNormij = dot(uij, vij);

			// normal force (linear spring-damper model)
			float forceN_elastic = kN * overlap;
			float forceN_damping = cN * uNormij;
			float forceN = forceN_elastic + forceN_damping;
			if (forceN < 0.0f) forceN = 0.0f;
			spheres[i].f += forceN * uij;

			// tangential displacement history & spring-damper friction
			float3 uTij = vij - uNormij * uij;
			float3 delta_t = spheres[i].wallContactHist + uTij * dt;
			delta_t = delta_t - dot(delta_t, uij) * uij;
			float3 forceT = -kT * delta_t - cT * uTij;

			// Coulomb friction limit check
			float max_friction = muFric * forceN;
			float forceTmag = length(forceT);
			if (forceTmag > max_friction && forceTmag > 1e-12f) {
				forceT = (forceT / forceTmag) * max_friction;
				if (kT > 0.0f) {
					delta_t = (-forceT - cT * uTij) / kT;
				}
			}
			
			// add forces and torques to sphere:
			spheres[i].wallContactHist = delta_t;
			spheres[i].f += forceT;
			spheres[i].t += cross(rc_i, forceT);
			
		}

		// -------------------------------------
		// top wall (at z = Box.z - 1.0):
		// -------------------------------------

		if ((zi + Ri) > zTop) {
			
			inContact = true;

			// unit normal pointing from top wall into domain (-z)
			const float3 uij = make_float3(0.0f, 0.0f, -1.0f);

			// geometry & contact point velocity (stationary wall => v_wall = 0)
			const float overlap = (zi + Ri) - zTop;
			const float3 rc_i = -Ri * uij;
			const float3 vij = spheres[i].v + cross(spheres[i].w, rc_i);
			const float uNormij = dot(uij, vij);

			// normal force (linear spring-damper model)
			float forceN_elastic = kN * overlap;
			float forceN_damping = cN * uNormij;
			float forceN = forceN_elastic + forceN_damping;
			if (forceN < 0.0f) forceN = 0.0f;
			spheres[i].f += forceN * uij;

			// tangential displacement history & spring-damper friction
			float3 uTij = vij - uNormij * uij;
			float3 delta_t = spheres[i].wallContactHist + uTij * dt;
			delta_t = delta_t - dot(delta_t, uij) * uij;
			float3 forceT = -kT * delta_t - cT * uTij;

			// Coulomb friction limit check
			float max_friction = muFric * forceN;
			float forceTmag = length(forceT);
			if (forceTmag > max_friction && forceTmag > 1e-12f) {
				forceT = (forceT / forceTmag) * max_friction;
				if (kT > 0.0f) {
					delta_t = (-forceT - cT * uTij) / kT;
				}
			}
			
			// add forces and torques to sphere:
			spheres[i].wallContactHist = delta_t;
			spheres[i].f += forceT;
			spheres[i].t += cross(rc_i, forceT);
			
		}

		// reset history when separated from both z-walls:
		if (!inContact) {
			spheres[i].wallContactHist = make_float3(0.0f, 0.0f, 0.0f);
		}
		
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate sphere-sphere interactions
// using the radix-sort lists:
// --------------------------------------------------------

__global__ void sphere_interactions_with_friction_radix_PSM(
	sphere* spheres,
	radixdata_psm radix,
	contact dem,
	int nSpheres,
	float3 Box,	
	int3 pbcFlag)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nSpheres) {		
		
		// -------------------------------
		// calculate cell ID:
		// -------------------------------
		
		/*
		int cellID = int(floor(spheres[i].r.x/radix.sizeCells))*radix.numCells.z*radix.numCells.y +  
			         int(floor(spheres[i].r.y/radix.sizeCells))*radix.numCells.z +
		             int(floor(spheres[i].r.z/radix.sizeCells));	
		*/
		
		int cellID = int(floorf((spheres[i].r.x / Box.x) * radix.numCells.x)) * radix.numCells.z * radix.numCells.y +
		             int(floorf((spheres[i].r.y / Box.y) * radix.numCells.y)) * radix.numCells.z +
		             int(floorf((spheres[i].r.z / Box.z) * radix.numCells.z));
				
		if (cellID < 0 || cellID > radix.nCells-1) return;
		
		// -------------------------------
		// loop over spheres in the same cell:
		// -------------------------------
		
		int start = radix.cellStart[cellID];
		if (start != -1) {
			int end = radix.cellEnd[cellID];
			for (int k=start; k<end; k++) {
				int j = radix.particleIndices[k];
				if (j < 0 || j >= nSpheres) continue;
				if (i==j) continue;
				pairwise_sphere_interaction_forces_with_friction(i,j,dem,spheres,radix,Box,pbcFlag);
			}
		}
				
		// -------------------------------
		// loop over neighboring cells:
		// -------------------------------
		
        for (int c=0; c<radix.nncells; c++) {
            // get neighboring cell ID
			int naborcellID = radix.cellMap[cellID*radix.nncells + c];
			int start = radix.cellStart[naborcellID];
			if (start != -1) {
				int end = radix.cellEnd[naborcellID];
				for (int k=start; k<end; k++) {
					int j = radix.particleIndices[k];
					if (j < 0 || j >= nSpheres) continue;
					if (i==j) continue;
					pairwise_sphere_interaction_forces_with_friction(i,j,dem,spheres,radix,Box,pbcFlag);
				}
			}
		}
		
	}
}



// --------------------------------------------------------
// IBM3D kernel to calculate i-j lubrication force.  The 
// model comes from Ladd & Verberg, Journal of Statistical
// Physics, 104 (2001) 1191.  See Eq. (74).
// --------------------------------------------------------

__device__ inline void pairwise_sphere_interaction_forces_with_friction(
	const int i, 
	const int j,
	const contact dem,
	sphere* spheres,
	radixdata_psm radix,
	float3 Box,
	int3 pbcFlag)
{
	float3 rij = spheres[i].r - spheres[j].r;
	rij -= roundf(rij/Box)*Box*pbcFlag;  // PBC's	
	const float r = length(rij);	
	const float Ri = spheres[i].rad;  // sphere radius
	const float Rj = spheres[j].rad;  // sphere radius 
	const float gapMax = 0.67f;       // max gap for lubrication forces
	const float cutoff = Ri + Rj + gapMax;		

	// -------------------------------
	// interaction range:
	// -------------------------------
	
	if (r < cutoff) {			
		
		float3 uij = rij/r;
		
		// -------------------------------
		// contact point relative velocity:
		// -------------------------------
		
		float3 rc_i = -Ri*uij;
		float3 rc_j =  Rj*uij;
		float3 v_ci = spheres[i].v + cross(spheres[i].w, rc_i);
		float3 v_cj = spheres[j].v + cross(spheres[j].w, rc_j);		
		float3 vij = v_ci - v_cj;      // Relative velocity at contact point (i relative to j)
		float uNormij = dot(uij, vij); // Normal component of relative velocity
		
		// -------------------------------		
		// lubrication force:
		// -------------------------------
		
		if (r > (Ri + Rj)) {
			
			const float nu = 0.1666666667f;
			const float lubforceMax = dem.lubforceMax;
						
			// normal lubrication force:
			float coeff = (Ri*Rj*Ri*Rj)/(Ri+Rj)/(Ri+Rj);			
			float gap = r - Ri - Rj;
			if (gap < 0.01f) gap = 0.01f;
			float invgap = 1.0f/gap - 1.0f/gapMax;		
			float lubforce = -6.0f*M_PI*nu*coeff*uNormij*invgap;
			float lubforcemag = fabs(lubforce);
			if (lubforcemag > lubforceMax) lubforce *= (lubforceMax/lubforcemag);
			spheres[i].f += lubforce*(uij);
								
			// tangential lubrication force:
			float3 uTanij = vij - uNormij*uij;  // tangential relative velocity
			float3 lubforceTan = -6.0f*M_PI*nu*Ri*logf(gapMax/gap)*uTanij;
			float lubforceTanmag = length(lubforceTan);
			if (lubforceTanmag > lubforceMax) lubforceTan *= (lubforceMax/lubforceTanmag);
			spheres[i].f += lubforceTan;
			spheres[i].t += cross(rc_i,lubforceTan);
		
		}
		
		// -------------------------------
		// contact force:
		// -------------------------------
		
		if (r < (Ri + Rj)) {
			
			// parameters from DEM struct
			const float kN = dem.kN;
			const float kT = dem.kT;
			const float cN = dem.cN;
			const float cT = dem.cT;
			const float muFric = dem.muFric;
			const float dt = 1.0f;   // assumed time step			
					
			// normal force (linear spring-damper model)
			const float overlap = Ri + Rj - r;
			float forceN_elastic = kN*overlap;
			float forceN_damping = cN*uNormij;
			float forceN = forceN_elastic + forceN_damping;
			if (forceN < 0.0f) forceN = 0.0f;
			spheres[i].f += forceN*uij;
						
			// find tangential contact history for i-j pair
			const int maxNbr = radix.maxContactNbrs;
			const int base = i*maxNbr;			
			int freeSlot = -1;
			int slot = find_or_alloc_contact_slot(i, j, maxNbr, radix.contactPartnerID, &freeSlot);
			float3 delta_t = (slot >= 0) ? radix.contactDeltaT[base + slot] : make_float3(0.0f, 0.0f, 0.0f);
			if (slot < 0 && freeSlot >= 0) {
				slot = freeSlot;
				radix.contactPartnerID[base + slot] = j;
				delta_t = make_float3(0.0f, 0.0f, 0.0f);
			}
			
			// tangential force (linear spring-damper model)	
			float3 uTij = vij - uNormij*uij;
			delta_t += uTij * dt;
			delta_t -= dot(delta_t, uij) * uij;			
			//float3 forceT = -cT*uTij;
			float3 forceT = -kT * delta_t - cT * uTij;
						
			// Coulomb friction limit check
			float max_friction = muFric*forceN;
			float forceTmag = length(forceT);
			if (forceTmag > max_friction && forceTmag > 1e-12f) {
				forceT = (forceT/forceTmag)*max_friction;
			}
			
			// update contact history array
			if (slot >= 0) {
				radix.contactDeltaT[base + slot] = delta_t;
			}
			
			// tangential force and torque added to sphere "i"
			spheres[i].f += forceT;
			spheres[i].t += cross(rc_i,forceT);
						
		}
	}	
}



// --------------------------------------------------------
// IBM3D kernel to calculate sphere-sphere interactions
// using the radix-sort lists with only relaxation
// --------------------------------------------------------

__global__ void sphere_interactions_relaxation_radix_PSM(
	sphere* spheres,
	radixdata_psm radix,
	contact dem,
	int nSpheres,
	float3 Box,	
	int3 pbcFlag)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nSpheres) {		
		
		// -------------------------------
		// calculate cell ID:
		// -------------------------------
		
		/*
		int cellID = int(floor(spheres[i].r.x/radix.sizeCells))*radix.numCells.z*radix.numCells.y +  
			         int(floor(spheres[i].r.y/radix.sizeCells))*radix.numCells.z +
		             int(floor(spheres[i].r.z/radix.sizeCells));	
		*/
		
		int cellID = int(floorf((spheres[i].r.x / Box.x) * radix.numCells.x)) * radix.numCells.z * radix.numCells.y +
		             int(floorf((spheres[i].r.y / Box.y) * radix.numCells.y)) * radix.numCells.z +
		             int(floorf((spheres[i].r.z / Box.z) * radix.numCells.z));
		
		if (cellID < 0 || cellID > radix.nCells-1) return;
		
		// -------------------------------
		// loop over spheres in the same cell:
		// -------------------------------
		
		int start = radix.cellStart[cellID];
		if (start != -1) {
			int end = radix.cellEnd[cellID];
			for (int k=start; k<end; k++) {
				int j = radix.particleIndices[k];
				if (j < 0 || j >= nSpheres) continue;
				if (i==j) continue;
				pairwise_sphere_interaction_forces_just_repulsion(i,j,dem,spheres,radix,Box,pbcFlag);
			}
		}
				
		// -------------------------------
		// loop over neighboring cells:
		// -------------------------------
		
        for (int c=0; c<radix.nncells; c++) {
            // get neighboring cell ID
			int naborcellID = radix.cellMap[cellID*radix.nncells + c];
			int start = radix.cellStart[naborcellID];
			if (start != -1) {
				int end = radix.cellEnd[naborcellID];
				for (int k=start; k<end; k++) {
					int j = radix.particleIndices[k];
					if (j < 0 || j >= nSpheres) continue;
					if (i==j) continue;
					pairwise_sphere_interaction_forces_just_repulsion(i,j,dem,spheres,radix,Box,pbcFlag);
				}
			}
		}
		
	}
}



// --------------------------------------------------------
// This kernel just calculates normal repulsion forces 
// between spheres, used when initially relaxing the particles
// --------------------------------------------------------

__device__ inline void pairwise_sphere_interaction_forces_just_repulsion(
	const int i, 
	const int j,
	const contact dem,
	sphere* spheres,
	radixdata_psm radix,
	float3 Box,
	int3 pbcFlag)
{
	float3 rij = spheres[i].r - spheres[j].r;
	rij -= roundf(rij/Box)*Box*pbcFlag;  // PBC's	
	const float r = length(rij);	
	const float Ri = spheres[i].rad;  // sphere radius
	const float Rj = spheres[j].rad;  // sphere radius 
	const float gap = 0.67f;          // additional gap
	const float cutoff = Ri + Rj + gap;		

	// -------------------------------
	// interaction range:
	// -------------------------------
		
	if (r < cutoff) {			
		
		float3 uij = rij/r;
		
		// -------------------------------
		// contact point relative velocity:
		// -------------------------------
		
		float3 rc_i = -Ri*uij;
		float3 rc_j =  Rj*uij;
		float3 v_ci = spheres[i].v + cross(spheres[i].w, rc_i);
		float3 v_cj = spheres[j].v + cross(spheres[j].w, rc_j);		
		float3 vij = v_ci - v_cj;      // Relative velocity at contact point (i relative to j)
		float uNormij = dot(uij, vij); // Normal component of relative velocity
				
		// -------------------------------
		// contact force:
		// -------------------------------
		
		// parameters from DEM struct
		const float kN = dem.kN;
		const float cN = dem.cN;
					
		// normal force (linear spring-damper model)
		const float overlap = cutoff - r;
		float forceN_elastic = kN*overlap;
		float forceN_damping = cN*uNormij;
		float forceN = forceN_elastic + forceN_damping;
		if (forceN < 0.0f) forceN = 0.0f;
		spheres[i].f += forceN*uij;			
		
	}	
}



// --------------------------------------------------------
// Find existing slot for partner j, or first 
// free slot (-1) if not present
// --------------------------------------------------------

__device__ inline int find_or_alloc_contact_slot(
	const int i,
	const int j,
	const int maxNeighbors,
	const int* __restrict__ partnerID,
	int* __restrict__ freeSlotOut)
{
	const int base = i * maxNeighbors;
	int freeSlot = -1;
	for (int s = 0; s < maxNeighbors; ++s) {
		int pid = partnerID[base + s];
		if (pid == j) return s;
		if (pid == -1 && freeSlot == -1) freeSlot = s;
	}
	*freeSlotOut = freeSlot;
	return -1;
}



// --------------------------------------------------------
// Lightweight kernel to clear separated sphere-sphere
// contact history slots (r >= Ri + Rj):
// --------------------------------------------------------

__global__ void cleanup_separated_sphere_contacts_PSM(
	const sphere* __restrict__ spheres,
	radixdata_psm radix,
	const int nSpheres,
	const float3 Box,
	const int3 pbcFlag)
{
	int i = blockIdx.x * blockDim.x + threadIdx.x;
	if (i >= nSpheres) return;

	const int maxNbr = radix.maxContactNbrs;
	const int base = i * maxNbr;
	const float3 ri = spheres[i].r;
	const float Ri = spheres[i].rad;

	for (int s = 0; s < maxNbr; ++s) {
		int j = radix.contactPartnerID[base + s];
		if (j < 0) continue; // slot already empty

		// Remove stale entries if partner index is invalid or spheres separated
		if (j >= nSpheres) {
			radix.contactPartnerID[base + s] = -1;
			radix.contactDeltaT[base + s] = make_float3(0.0f, 0.0f, 0.0f);
			continue;
		}

		float3 rij = ri - spheres[j].r;
		rij -= roundf(rij / Box) * Box * pbcFlag;
		const float dist = length(rij);
		const float contactDist = Ri + spheres[j].rad;

		if (dist >= contactDist) {
			radix.contactPartnerID[base + s] = -1;
			radix.contactDeltaT[base + s] = make_float3(0.0f, 0.0f, 0.0f);
		}
	}
}











// ******************************************************************************
//	Radix sorting kernels...
// ******************************************************************************














// --------------------------------------------------------
// IBM3D kernel to build the cellMap array for radix sort:
// --------------------------------------------------------

__global__ void build_radix_cellMap_PSM(
	radixdata_psm radix)
{
	// define cell:
	int i = blockIdx.x*blockDim.x + threadIdx.x;
	
	if (i < radix.nCells) {	
		// calculate cell's x,y,z coordinates:				
		int cellx = i/(radix.numCells.y*radix.numCells.z);
		int celly = (i/radix.numCells.z)%radix.numCells.y;
		int cellz = i%radix.numCells.z;
				
		// determine neighboring cells:		
		int cnt = 0;
		int offst = i*radix.nncells;		
		for (int cx = cellx-1; cx < cellx+2; cx++) {
			for (int cy = celly-1; cy < celly+2; cy++) {
				for (int cz = cellz-1; cz < cellz+2; cz++) {
					// do not include current bin
					if (cx==cellx && cy==celly && cz==cellz) continue;
					// cell index of neighbor (re-using the bin_index function)
					radix.cellMap[offst+cnt] = cell_index_PSM(cx,cy,cz,radix.numCells);
					// update counter
					cnt++;
				}
			}
		}		
	}	
}



// --------------------------------------------------------
// IBM3D kernel to radix cell ID:
// --------------------------------------------------------

__device__ inline int cell_index_PSM(
	int i, 
	int j,
	int k, 
	const int3 size)
{
    if (i < 0) i += size.x;
    if (i >= size.x) i -= size.x;
    if (j < 0) j += size.y;
    if (j >= size.y) j -= size.y;
    if (k < 0) k += size.z;
    if (k >= size.z) k -= size.z;
    return i*size.z*size.y + j*size.z + k;
}



// --------------------------------------------------------
// IBM3D kernel to find cellIDs for each sphere for radix-sort:
// --------------------------------------------------------

__global__ void calculate_radix_cellIDs_per_sphere_PSM(
	sphere* spheres,
	radixdata_psm radix,
	float3 Box,
	int nSpheres)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nSpheres) {		
		/*
		int cellID = int(floor(spheres[i].r.x/radix.sizeCells))*radix.numCells.z*radix.numCells.y +  
			         int(floor(spheres[i].r.y/radix.sizeCells))*radix.numCells.z +
		             int(floor(spheres[i].r.z/radix.sizeCells));
		*/		
		int cellID = int(floorf((spheres[i].r.x / Box.x) * radix.numCells.x)) * radix.numCells.z * radix.numCells.y +
		             int(floorf((spheres[i].r.y / Box.y) * radix.numCells.y)) * radix.numCells.z +
		             int(floorf((spheres[i].r.z / Box.z) * radix.numCells.z));
		
		if (cellID < 0 || cellID > radix.nCells-1) cellID = radix.nCells;  // for beads in backfill zone
		radix.particleCellIDs[i] = cellID;
		radix.particleIndices[i] = i;			
	}
}



// --------------------------------------------------------
// IBM3D kernel to find the starting and ending indices
// for each cell block:
// --------------------------------------------------------

__global__ void calculate_radix_cell_offsets_PSM(
	sphere* spheres,
	radixdata_psm radix,
	int nSpheres)
{
	// define bead:
	int i = blockIdx.x*blockDim.x + threadIdx.x;		
	if (i < nSpheres) {
		int cell = radix.particleCellIDs[i];  // this should be sorted
		// ignore out-of-bounds sentinel hash:
	    if (cell < 0 || cell >= radix.nCells) return;
		// find start and end index:
		if (i == 0 || cell != radix.particleCellIDs[i-1]) radix.cellStart[cell] = i;
		if (i == nSpheres-1 || cell != radix.particleCellIDs[i+1]) radix.cellEnd[cell] = i+1;
	}
}



// --------------------------------------------------------
// IBM3D kernel to map sphere indices after a re-order:
// --------------------------------------------------------

__global__ void update_new_bead_indices_PSM(
	radixdata_psm radix,
	int nSpheres)
{
	// define bead:
	int newIndex = blockIdx.x*blockDim.x + threadIdx.x;
	if (newIndex < nSpheres) {
	    // Read which original bead ID was moved to 'newIndex'
	    int originalID = radix.particleIndices[newIndex];
	    // Write the mapping: originalID -> newIndex
		radix.newParticleIndices[originalID] = newIndex;		
	}
}






